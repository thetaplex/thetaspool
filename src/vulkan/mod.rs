//! Vulkan compute backend for GPUs without Metal or CUDA, such as Intel Iris
//! Xe and other integrated GPUs, ADR 17.
//!
//! The Vulkan loader (`vulkan-1.dll` / `libvulkan.so.1`) is opened at run
//! time through `ash`, so the build needs no Vulkan SDK and a machine without
//! a driver runs on the CPU. Shaders are GLSL (`matvec.comp`) compiled to
//! SPIR-V ahead of time with `just shaders`; the `.spv` files are checked in.
//!
//! The trunk's matrix products (`Model::mm`) and the routed experts
//! (`experts.rs`, ADR 50) run here; attention, norms and every weight type
//! without a shader stay on the CPU. Weights are copied into the GPU's own
//! memory, through a staging buffer when the CPU cannot write it.

use crate::gguf::GgmlType;
use crate::model::timed;
use crate::quant::QMatrix;
use ash::vk;
use std::collections::HashMap;
use std::sync::Mutex;

mod attention;
mod experts;
mod tune;
pub(crate) use attention::Attention;
pub(crate) use experts::Moe;
use std::sync::OnceLock;
use tune::Kernel;

/// Tokens per thread (`NT` in matvec.comp).
const NT: usize = 8;
/// Threads per workgroup, the `local_size_x` of every shader.
const WG: usize = 64;
/// Bytes past each weight matrix, so the shader's unaligned word reads at the
/// end of a row stay inside the buffer.
const PAD: usize = 32;
/// Push constant bytes: the most any shader has, 9 words.
const PUSH: usize = 36;
/// No index list, or no bias (`NONE` in the shaders).
const NONE: u32 = u32::MAX;
/// Descriptor sets: one per weight buffer, and one for the work buffer.
const SETS: u32 = 4096;

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!($name, ".spv")).as_slice()
    };
}
use spv;

/// Weight types with a kernel, and their SPIR-V.
const TYPES: [(GgmlType, &[u8]); 6] = [
    (GgmlType::Q8_0, spv!("matvec_q8_0")),
    (GgmlType::Q4_0, spv!("matvec_q4_0")),
    (GgmlType::IQ4NL, spv!("matvec_iq4nl")),
    (GgmlType::MXFP4, spv!("matvec_mxfp4")),
    (GgmlType::Q4K, spv!("matvec_q4k")),
    (GgmlType::Q5K, spv!("matvec_q5k")),
];

/// A buffer with memory of its own.
struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    size: usize,
    /// Mapped for its whole life when host-visible, else null.
    ptr: *mut u8,
    /// Names the buffer to the shaders; null for staging buffers.
    set: vk::DescriptorSet,
}

/// What a buffer is for, which picks its memory type.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// The GPU's own memory: weights and the work buffer.
    Local,
    /// Host memory the CPU writes and the GPU copies from.
    Up,
    /// Host memory the GPU copies to and the CPU reads.
    Down,
}

struct State {
    /// Trunk weights by (address, length) of their bytes in the GGUF map;
    /// None when they did not fit the budget.
    weights: HashMap<(usize, usize), Option<Buf>>,
    /// Bytes of `weights` and `biases`.
    weight_bytes: usize,
    /// The experts' biases by layer; None when they did not fit.
    biases: HashMap<usize, Option<Buf>>,
    /// Copies of the layers' keys and values.
    mirrors: HashMap<usize, attention::Mirror>,
    /// Attention pipelines by head size, made on first use.
    attention: Vec<(usize, Option<attention::Tuned>)>,
    /// The routed experts held in the GPU's memory.
    slots: experts::Slots,
    /// Inputs, activations and results of one submission, grown as needed.
    up: Option<Buf>,
    work: Option<Buf>,
    down: Option<Buf>,
}

pub struct Vulkan {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    /// Memory type of each [`Kind`].
    types: [u32; 3],
    max_range: usize,
    budget: usize,
    /// On an integrated GPU, device-local allocations consume system RAM too.
    shared_budget: usize,
    integrated: bool,
    /// Run one-token work even on an integrated GPU, for tests.
    single: bool,
    /// Copy weights through a staging buffer even where the CPU can write the
    /// GPU's memory, as on a discrete GPU, for tests.
    staged: bool,
    name: String,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    /// The matrix kernels of each of `TYPES`, timed on first use (tune.rs).
    tuned: [OnceLock<Option<tune::Tuned>>; TYPES.len()],
    /// Shapes not to time, for one token and for more.
    forced: [Option<(u32, u32)>; 2],
    /// Under `THETASPOOL_PROFILE`, where the queue can: two GPU timestamps, the
    /// bits of them that count, and the nanoseconds of a step.
    stamps: Option<(vk::QueryPool, u64, f32)>,
    /// When the GPU was opened, for the times printed under the profile.
    opened: std::time::Instant,
    /// Seconds an empty submission takes.
    latency: OnceLock<f64>,
    act: vk::Pipeline,
    sum: vk::Pipeline,
    pool: vk::DescriptorPool,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    st: Mutex<State>,
}

// The raw handles and mapped pointers are only used under `st`'s lock.
unsafe impl Send for Vulkan {}
unsafe impl Sync for Vulkan {}

fn env_flag(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// Single-token work is better kept on the CPU when device-local memory is
/// shared with the CPU and there is no transfer to hide.
fn use_vulkan(integrated: bool, tokens: usize) -> bool {
    !integrated || tokens != 1
}

/// The current scalar Vulkan kernels run slower than the CPU's SIMD kernels on
/// some integrated GPUs: Intel Iris Xe (about half the prompt speed) and
/// Qualcomm Adreno X1-85 (13.7 against 20.4 tok/s on a 923-token Qwen4 prompt).
/// Use the CPU by default there; `THETASPOOL_VULKAN=1` forces Vulkan for
/// kernel development and benchmarking.
fn force_integrated(mode: &Option<String>) -> bool {
    matches!(mode.as_deref(), Some("1") | Some("force"))
}

/// Vendor IDs of Intel and Qualcomm, whose integrated GPUs default to the CPU path.
const SLOWER_THAN_CPU: [u32; 2] = [0x8086, 0x5143];

/// Which of the `devices`, (type, vendor ID), to use: a discrete GPU, else an
/// integrated one, else a virtual one. An integrated GPU that defaults to the
/// CPU is passed over unless forced, and a software device unless `allow_cpu`.
fn choose(
    devices: &[(vk::PhysicalDeviceType, u32)],
    allow_cpu: bool,
    force_integrated: bool,
) -> Option<usize> {
    use vk::PhysicalDeviceType as T;
    let rank = |&(t, vendor): &(T, u32)| match t {
        T::DISCRETE_GPU => Some(0),
        T::INTEGRATED_GPU if force_integrated || !SLOWER_THAN_CPU.contains(&vendor) => Some(1),
        T::VIRTUAL_GPU => Some(2),
        T::CPU if allow_cpu => Some(3),
        _ => None,
    };
    (0..devices.len())
        .filter_map(|i| Some((rank(&devices[i])?, i)))
        .min()
        .map(|(_, i)| i)
}

fn device_name(props: &vk::PhysicalDeviceProperties) -> String {
    props
        .device_name_as_c_str()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

impl Vulkan {
    /// The GPU [`choose`] picks; None
    /// without a loader, a device or a compute queue, or when
    /// `THETASPOOL_VULKAN=0`. Software devices (llvmpipe) are skipped unless
    /// `THETASPOOL_VULKAN=cpu`, which tests use.
    pub fn new() -> Option<Self> {
        let mode = env_flag("THETASPOOL_VULKAN");
        // A Mac runs on Metal unless the variable asks for Vulkan.
        if mode.as_deref() == Some("0") || (mode.is_none() && cfg!(target_os = "macos")) {
            return None;
        }
        let quiet = mode.is_none();
        let number = |name| env_flag(name).and_then(|v| v.parse::<u32>().ok());
        let lanes = number("THETASPOOL_VULKAN_LANES")
            .filter(|n| n.is_power_of_two() && *n <= WG as u32)
            .map(|n| (n, 1));
        let tile = number("THETASPOOL_VULKAN_TILE")
            .filter(|n| [1, 4].contains(n))
            .map(|n| (1, n));
        match unsafe {
            Self::init(
                mode.as_deref() == Some("cpu"),
                force_integrated(&mode),
                quiet,
                [lanes, tile],
            )
        } {
            Ok(v) => Some(v),
            Err(e) => {
                if mode.is_some() {
                    eprintln!("vulkan: {e}");
                }
                None
            }
        }
    }
}

/// Sends stderr to /dev/null until dropped. While the loader lists devices,
/// Vulkan drivers that cannot open one print errors (for example Mesa's
/// Qualcomm driver in WSL: "TU: error: ... failed to open device"). The
/// automatic probe hides them; `THETASPOOL_VULKAN` set shows them.
#[cfg(unix)]
struct QuietStderr(Option<libc::c_int>);

#[cfg(unix)]
impl QuietStderr {
    fn new() -> Self {
        unsafe {
            let saved = libc::dup(2);
            let null = libc::open(c"/dev/null".as_ptr(), libc::O_WRONLY);
            if saved < 0 || null < 0 {
                for fd in [saved, null] {
                    if fd >= 0 {
                        libc::close(fd);
                    }
                }
                return Self(None);
            }
            libc::dup2(null, 2);
            libc::close(null);
            Self(Some(saved))
        }
    }
}

#[cfg(unix)]
impl Drop for QuietStderr {
    fn drop(&mut self) {
        if let Some(saved) = self.0 {
            unsafe {
                libc::dup2(saved, 2);
                libc::close(saved);
            }
        }
    }
}

/// Every buffer: storage, and copies both ways.
const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// Whether `name` is one of the extensions `listed`.
fn has(listed: &[vk::ExtensionProperties], name: &std::ffi::CStr) -> bool {
    listed
        .iter()
        .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
}

/// A `map_err` for a failed call named `what`.
fn err(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |e| format!("{what}: {e}")
}

impl Vulkan {
    /// [`Self::new`] with one kernel shape, one-token work included, for tests
    /// and `examples/vkbench.rs`.
    #[doc(hidden)]
    pub fn with_shape(lanes: u32, tile: u32) -> Option<Self> {
        let mut v = Self::new()?;
        v.set_shape(lanes, tile);
        Some(v)
    }

    /// [`Self::with_shape`] on an open GPU: a driver may refuse to open one
    /// many times in a process.
    #[doc(hidden)]
    pub fn set_shape(&mut self, lanes: u32, tile: u32) {
        self.single = true;
        self.respecialize((lanes, tile));
    }

    unsafe fn init(
        allow_cpu: bool,
        force_integrated: bool,
        quiet: bool,
        forced: [Option<(u32, u32)>; 2],
    ) -> Result<Self, String> {
        #[cfg(unix)]
        let quiet = quiet.then(QuietStderr::new);
        #[cfg(not(unix))]
        let _ = quiet;
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"thetaspool")
            .api_version(vk::API_VERSION_1_1);
        // Drivers that are not fully conformant, such as MoltenVK, are only
        // listed when the portability extension is asked for.
        let listed = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(err("instance extensions"))?;
        let portable = has(&listed, ash::khr::portability_enumeration::NAME);
        let wanted = [ash::khr::portability_enumeration::NAME.as_ptr()];
        let mut ici = vk::InstanceCreateInfo::default().application_info(&app);
        if portable {
            ici = ici
                .enabled_extension_names(&wanted)
                .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        let instance =
            unsafe { entry.create_instance(&ici, None) }.map_err(err("create instance"))?;
        // From here on, `instance` is destroyed on error by `Fail`.
        let fail = Fail(&instance);
        let pds = unsafe { instance.enumerate_physical_devices() }.map_err(err("devices"))?;
        #[cfg(unix)]
        drop(quiet);
        let usable: Vec<_> = pds
            .iter()
            .filter_map(|&pd| {
                let props = unsafe { instance.get_physical_device_properties(pd) };
                if props.api_version < vk::API_VERSION_1_1 {
                    return None;
                }
                let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) }
                    .iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))?;
                Some((pd, props, qf as u32))
            })
            .collect();
        let kinds: Vec<_> = usable
            .iter()
            .map(|d| (d.1.device_type, d.1.vendor_id))
            .collect();
        let Some(chosen) = choose(&kinds, allow_cpu, force_integrated) else {
            // Say why when the only GPUs are ones that default to the CPU.
            return Err(match choose(&kinds, allow_cpu, true) {
                Some(i) => format!(
                    "{}: this integrated GPU defaults to the faster CPU path; set THETASPOOL_VULKAN=1 to force Vulkan",
                    device_name(&usable[i].1)
                ),
                None => "no Vulkan GPU with a compute queue".to_string(),
            });
        };
        let (pd, props, qf) = usable[chosen];
        let name = device_name(&props);
        let integrated = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;

        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf)
            .queue_priorities(&prio)];
        let listed = unsafe { instance.enumerate_device_extension_properties(pd) }
            .map_err(err("device extensions"))?;
        let memory_budget = has(&listed, ash::ext::memory_budget::NAME);
        // The portability subset must be enabled where it is listed.
        let wanted: Vec<_> = [
            ash::khr::portability_subset::NAME,
            ash::ext::memory_budget::NAME,
        ]
        .into_iter()
        .filter(|n| has(&listed, n))
        .map(std::ffi::CStr::as_ptr)
        .collect();
        let device = unsafe {
            instance.create_device(
                pd,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&qci)
                    .enabled_extension_names(&wanted),
                None,
            )
        }
        .map_err(err("create device"))?;
        let queue = unsafe { device.get_device_queue(qf, 0) };

        // Drivers may refuse storage buffers in some memory types (Adreno takes
        // only one of its host-visible ones), so ask with a small buffer: the
        // answer is the same for every buffer of this usage.
        let usable = unsafe {
            device
                .create_buffer(&vk::BufferCreateInfo::default().size(4).usage(USAGE), None)
                .map(|b| {
                    let bits = device.get_buffer_memory_requirements(b).memory_type_bits;
                    device.destroy_buffer(b, None);
                    bits
                })
                .unwrap_or(0)
        };
        let mut budgets = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mp2 = vk::PhysicalDeviceMemoryProperties2::default();
        if memory_budget {
            mp2 = mp2.push_next(&mut budgets);
        }
        unsafe { instance.get_physical_device_memory_properties2(pd, &mut mp2) };
        let mp = mp2.memory_properties;
        let types = &mp.memory_types[..mp.memory_type_count as usize];
        let heap_of = |i: usize| types[i].heap_index as usize;
        let size_of = |i: usize| mp.memory_heaps[heap_of(i)].size;
        let has_flags = |i: usize, f| usable & (1 << i) != 0 && types[i].property_flags.contains(f);
        use vk::MemoryPropertyFlags as F;
        let host = F::HOST_VISIBLE | F::HOST_COHERENT;
        // The GPU's own memory: its largest device-local heap (a discrete GPU
        // may also have a small one the CPU can write), and of that heap a
        // host-visible type if there is one.
        let local = (0..types.len())
            .filter(|&i| has_flags(i, F::DEVICE_LOCAL))
            .max_by_key(|&i| (size_of(i), has_flags(i, host)))
            .or_else(|| (0..types.len()).find(|&i| has_flags(i, host)));
        let up = (0..types.len())
            .filter(|&i| has_flags(i, host))
            .min_by_key(|&i| has_flags(i, F::DEVICE_LOCAL));
        let down = (0..types.len())
            .find(|&i| has_flags(i, host | F::HOST_CACHED))
            .or(up);
        let (Some(local), Some(up), Some(down)) = (local, up, down) else {
            unsafe { device.destroy_device(None) };
            return Err(format!("{name}: no memory for storage buffers"));
        };
        let heap = size_of(local) as usize;
        // THETASPOOL_VULKAN_GB, else: on an integrated GPU a quarter of the
        // heap, which is the system RAM the CPU's expert cache also needs; on
        // a discrete one 9/10 of what the heap has free, or 8/10 of the heap
        // where the driver does not say, for the work buffers and the driver.
        let auto = if integrated {
            heap / 4
        } else if memory_budget {
            let i = heap_of(local);
            budgets.heap_budget[i].saturating_sub(budgets.heap_usage[i]) as usize / 10 * 9
        } else {
            heap / 10 * 8
        };
        let budget = env_flag("THETASPOOL_VULKAN_GB")
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(auto, |gb| (gb * 1e9) as usize);
        if env_flag("THETASPOOL_PROFILE").is_some() {
            eprintln!(
                "vulkan: {name}, integrated {integrated}, memory types local {local} (mapped {}), up {up}, down {down}, heap {:.1} GB, budget {:.1} GB, memory_budget {memory_budget}, max storage range {} MB",
                has_flags(local, host),
                heap as f64 / 1e9,
                budget as f64 / 1e9,
                props.limits.max_storage_buffer_range >> 20,
            );
        }

        // Everything below belongs to `device`; on error, destroying the
        // device and instance is enough for a process that then runs on the CPU.
        let made = (|| -> Result<_, String> {
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let set_layout = unsafe {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
            }
            .map_err(err("descriptor layout"))?;
            let pc = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(PUSH as u32)];
            // Set 0 holds weights, set 1 the work buffer.
            let sl = [set_layout; 2];
            let layout = unsafe {
                device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&sl)
                        .push_constant_ranges(&pc),
                    None,
                )
            }
            .map_err(err("pipeline layout"))?;
            let act = pipeline(&device, layout, spv!("act"), &[])?;
            let sum = pipeline(&device, layout, spv!("sum"), &[])?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(SETS)];
            let pool = unsafe {
                device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                        .max_sets(SETS)
                        .pool_sizes(&sizes),
                    None,
                )
            }
            .map_err(err("descriptor pool"))?;
            let cmd_pool = unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(qf)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            }
            .map_err(err("command pool"))?;
            let cmd = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }
            .map_err(err("command buffer"))?[0];
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(err("fence"))?;
            Ok((set_layout, layout, act, sum, pool, cmd_pool, cmd, fence))
        })();
        let (set_layout, layout, act, sum, pool, cmd_pool, cmd, fence) = match made {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_device(None) };
                return Err(e);
            }
        };
        std::mem::forget(fail);
        // Only the profile reads them.
        let queues = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let bits = queues[qf as usize].timestamp_valid_bits;
        let stamps = (bits > 0 && std::env::var_os("THETASPOOL_PROFILE").is_some())
            .then(|| {
                let info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2);
                unsafe { device.create_query_pool(&info, None) }.ok()
            })
            .flatten()
            .map(|pool| {
                let mask = u64::MAX >> (64 - bits.min(64));
                (pool, mask, props.limits.timestamp_period)
            });
        Ok(Self {
            _entry: entry,
            instance,
            physical: pd,
            device,
            queue,
            types: [local as u32, up as u32, down as u32],
            max_range: props.limits.max_storage_buffer_range as usize,
            budget,
            shared_budget: if integrated { budget } else { 0 },
            integrated,
            single: false,
            staged: false,
            name,
            set_layout,
            layout,
            tuned: Default::default(),
            forced,
            stamps,
            opened: std::time::Instant::now(),
            latency: OnceLock::new(),
            act,
            sum,
            pool,
            cmd_pool,
            cmd,
            fence,
            st: Mutex::new(State {
                weights: HashMap::new(),
                weight_bytes: 0,
                biases: HashMap::new(),
                mirrors: HashMap::new(),
                attention: Vec::new(),
                slots: experts::Slots::default(),
                up: None,
                work: None,
                down: None,
            }),
        })
    }

    /// The GPU's name, as the driver reports it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Maximum device-cache allocation that also needs to fit in host RAM.
    /// Discrete GPUs have their own local heap and do not reserve system RAM.
    pub fn shared_memory_budget(&self) -> usize {
        self.shared_budget
    }

    /// The same shape for both, for tests and `examples/vkbench.rs`.
    fn respecialize(&mut self, shape: (u32, u32)) {
        self.forced = [Some(shape); 2];
        for t in &mut self.tuned {
            if let Some(Some(t)) = t.take() {
                for k in t.kernels {
                    unsafe { self.device.destroy_pipeline(k.pipeline, None) };
                }
            }
        }
    }

    /// Whether a matrix has a kernel.
    pub fn supports(&self, m: &QMatrix) -> bool {
        m.cols.is_multiple_of(32)
            && m.data.len() + PAD <= self.max_range
            && TYPES.iter().any(|t| t.0 == m.ty)
    }

    /// The kernel for `tokens` tokens of a matrix, if it has one.
    fn kernel(&self, ty: GgmlType, cols: usize, bytes: usize, tokens: usize) -> Option<Kernel> {
        if !cols.is_multiple_of(32) || bytes + PAD > self.max_range {
            return None;
        }
        Some(self.tuned(ty)?.kernels[usize::from(tokens > 1)])
    }

    /// Whether work on `tokens` tokens is worth a submission here.
    fn takes(&self, tokens: usize) -> bool {
        self.single || use_vulkan(self.integrated, tokens)
    }

    fn alloc(&self, size: usize, kind: Kind) -> Result<Buf, vk::Result> {
        let d = &self.device;
        let mem_type = self.types[kind as usize];
        let buf = unsafe {
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size as u64)
                    .usage(USAGE)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let mut b = Buf {
            buf,
            mem: vk::DeviceMemory::null(),
            size,
            ptr: std::ptr::null_mut(),
            set: vk::DescriptorSet::null(),
        };
        let filled = (|| unsafe {
            let req = d.get_buffer_memory_requirements(buf);
            if req.memory_type_bits & (1 << mem_type) == 0 {
                return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            }
            b.mem = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )?;
            d.bind_buffer_memory(buf, b.mem, 0)?;
            let mp = self
                .instance
                .get_physical_device_memory_properties(self.physical);
            if mp.memory_types[mem_type as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            {
                let flags = vk::MemoryMapFlags::empty();
                b.ptr = d.map_memory(b.mem, 0, vk::WHOLE_SIZE, flags)?.cast();
            }
            if kind == Kind::Local {
                let sl = [self.set_layout];
                b.set = d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&sl),
                )?[0];
                let info = [vk::DescriptorBufferInfo::default()
                    .buffer(buf)
                    .range(vk::WHOLE_SIZE)];
                d.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(b.set)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&info)],
                    &[],
                );
            }
            Ok(())
        })();
        match filled {
            Ok(()) => Ok(b),
            Err(e) => {
                self.free(b);
                Err(e)
            }
        }
    }

    /// Only when no submission is running.
    fn free(&self, b: Buf) {
        unsafe {
            if b.set != vk::DescriptorSet::null() {
                let _ = self.device.free_descriptor_sets(self.pool, &[b.set]);
            }
            self.device.destroy_buffer(b.buf, None);
            self.device.free_memory(b.mem, None);
        }
    }

    /// `slot` grown to at least `size` bytes: its buffer, set and mapping.
    fn grow(
        &self,
        slot: &mut Option<Buf>,
        size: usize,
        kind: Kind,
    ) -> Option<(vk::Buffer, vk::DescriptorSet, *mut u8)> {
        if slot.as_ref().is_none_or(|b| b.size < size) {
            if let Some(b) = slot.take() {
                self.free(b);
            }
            let rounded = size.next_power_of_two().min(self.max_range.max(size));
            *slot = Some(self.alloc(rounded, kind).ok()?);
            if rounded >= 1 << 20 && std::env::var_os("THETASPOOL_PROFILE").is_some() {
                eprintln!("vulkan: a buffer grew to {} MB", rounded >> 20);
            }
        }
        slot.as_ref().map(|b| (b.buf, b.set, b.ptr))
    }

    /// Record `commands` and start them; [`Self::wait`] for the end.
    fn submit(&self, commands: impl FnOnce(vk::CommandBuffer)) -> Result<(), vk::Result> {
        let (d, c) = (&self.device, self.cmd);
        unsafe {
            d.begin_command_buffer(
                c,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            commands(c);
            // Make the results visible to the CPU's reads.
            self.barrier();
            d.end_command_buffer(c)?;
            let cbs = [c];
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&cbs)],
                self.fence,
            )
        }
    }

    /// Note the GPU's time in the command buffer: `end` false first, then true.
    fn stamp(&self, end: bool) {
        let Some((pool, ..)) = self.stamps else {
            return;
        };
        let (d, c) = (&self.device, self.cmd);
        let stage = if end {
            vk::PipelineStageFlags::BOTTOM_OF_PIPE
        } else {
            unsafe { d.cmd_reset_query_pool(c, pool, 0, 2) };
            vk::PipelineStageFlags::TOP_OF_PIPE
        };
        unsafe { d.cmd_write_timestamp(c, stage, pool, u32::from(end)) };
    }

    /// Milliseconds between the two stamps of the last submission waited for.
    fn stamped_ms(&self) -> Option<f64> {
        let (pool, mask, period) = self.stamps?;
        let mut t = [0u64; 2];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        unsafe { self.device.get_query_pool_results(pool, 0, &mut t, flags) }.ok()?;
        Some((t[1].wrapping_sub(t[0]) & mask) as f64 * f64::from(period) / 1e6)
    }

    fn wait(&self) -> Result<(), vk::Result> {
        unsafe {
            self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            self.device.reset_fences(&[self.fence])
        }
    }

    /// Everything recorded before is done, and visible to everything after.
    /// ponytail: one full barrier; narrower stages if a profile shows them.
    fn barrier(&self) {
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(A::MEMORY_WRITE)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ)];
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd,
                S::ALL_COMMANDS,
                S::ALL_COMMANDS | S::HOST,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
    }

    fn copy(&self, from: vk::Buffer, at: usize, to: vk::Buffer, to_at: usize, len: usize) {
        let region = [vk::BufferCopy {
            src_offset: at as u64,
            dst_offset: to_at as u64,
            size: len as u64,
        }];
        unsafe { self.device.cmd_copy_buffer(self.cmd, from, to, &region) };
    }

    /// Set `set` of the pipeline layout.
    fn bind(&self, set: u32, what: vk::DescriptorSet) {
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                set,
                &[what],
                &[],
            );
        }
    }

    /// `pipeline` over `x` by `y` threads.
    fn dispatch(&self, pipeline: vk::Pipeline, push: &[u32], x: usize, y: usize) {
        let push: Vec<u8> = push.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (d, c) = (&self.device, self.cmd);
        unsafe {
            d.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_push_constants(c, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(c, x.div_ceil(WG) as u32, y as u32, 1);
        }
    }

    /// The trunk matrix `m` in the GPU's memory, copied there on first use;
    /// None when it does not fit.
    fn weights(&self, st: &mut State, m: &QMatrix) -> Option<vk::DescriptorSet> {
        let key = (m.data.as_ptr() as usize, m.data.len());
        if !st.weights.contains_key(&key) {
            let b = self.upload(st, m.data);
            st.weights.insert(key, b);
        }
        st.weights[&key].as_ref().map(|b| b.set)
    }

    /// `data` in a new buffer in the GPU's memory, if the budget has room.
    fn upload(&self, st: &mut State, data: &[u8]) -> Option<Buf> {
        let size = (data.len() + PAD).next_multiple_of(16);
        if st.weight_bytes + st.slots.bytes() + size > self.budget {
            return None;
        }
        let b = self.alloc(size, Kind::Local).ok()?;
        if let Err(e) = self.fill(&b, data) {
            eprintln!("vulkan: copying weights: {e}");
            self.free(b);
            return None;
        }
        st.weight_bytes += size;
        Some(b)
    }

    /// Whether the CPU writes `b` directly.
    fn mapped(&self, b: &Buf) -> bool {
        !b.ptr.is_null() && !self.staged
    }

    /// `data` and the padding after it into the new buffer `to`.
    fn fill(&self, to: &Buf, data: &[u8]) -> Result<(), vk::Result> {
        let write = |p: *mut u8| unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
            std::ptr::write_bytes(p.add(data.len()), 0, to.size - data.len());
        };
        if self.mapped(to) {
            write(to.ptr);
            return Ok(());
        }
        let staging = self.alloc(to.size, Kind::Up)?;
        write(staging.ptr);
        let done = self
            .submit(|_| self.copy(staging.buf, 0, to.buf, 0, to.size))
            .and_then(|()| self.wait());
        self.free(staging);
        done
    }

    /// `m` times each of `xs`, waiting for the result; None when `m` has no
    /// kernel or its weights do not fit.
    pub fn matmul(&self, m: &QMatrix, xs: &[impl AsRef<[f32]>]) -> Option<Vec<Vec<f32>>> {
        self.matmul_each(std::slice::from_ref(m), xs)?.pop()
    }

    /// One submission of each of `ms` over its own rows of `xs`, listed in
    /// `users`, as experts are run; with one token each, by the one-token
    /// kernel. For `examples/vkbench.rs`.
    #[doc(hidden)]
    pub fn matmul_users(&self, ms: &[QMatrix], xs: &[&[f32]], users: &[Vec<u32>]) -> Option<()> {
        let tokens = users.iter().map(Vec::len).max().unwrap_or(0);
        let kernels = ms
            .iter()
            .map(|m| self.kernel(m.ty, m.cols, m.data.len(), tokens))
            .collect::<Option<Vec<_>>>()?;
        let mut st = self.st.lock().unwrap();
        let st = &mut *st;
        let jobs = ms
            .iter()
            .zip(kernels)
            .map(|(m, k)| Some((k, self.weights(st, m)?)))
            .collect::<Option<Vec<_>>>()?;
        self.products(st, ms, &jobs, xs, Some(users)).map(drop)
    }

    /// [`Self::matmul`] of the same `xs` by each of `ms`, in one submission;
    /// None unless all of them can run here.
    pub fn matmul_each(
        &self,
        ms: &[QMatrix],
        xs: &[impl AsRef<[f32]>],
    ) -> Option<Vec<Vec<Vec<f32>>>> {
        // On integrated GPUs, one-token decoding does not amortise Vulkan's
        // command submission and fence wait. Let the CPU's SIMD matvec handle
        // it; retain Vulkan for batched prompt work.
        if ms.is_empty() || xs.is_empty() || !self.takes(xs.len()) {
            return None;
        }
        let of: Vec<_> = ms.iter().map(|m| (m.ty, m.data.len())).collect();
        if !self.faster(&of, xs.len()) {
            return None;
        }
        let kernels = ms
            .iter()
            .map(|m| self.kernel(m.ty, m.cols, m.data.len(), xs.len()))
            .collect::<Option<Vec<_>>>()?;
        let (ntok, cols) = (xs.len(), ms[0].cols);
        let xn = ntok * cols;
        let yn: usize = ms.iter().map(|m| ntok * m.rows).sum();
        if (xn + yn) * 4 > self.max_range || ms.iter().any(|m| m.cols != cols) {
            return None;
        }
        let mut st = self.st.lock().unwrap();
        let st = &mut *st;
        let jobs = ms
            .iter()
            .zip(kernels)
            .map(|(m, k)| Some((k, self.weights(st, m)?)))
            .collect::<Option<Vec<_>>>()?;
        let y = timed(". vk matmul", || self.products(st, ms, &jobs, xs, None))?;
        let mut y = y.as_slice();
        Some(
            ms.iter()
                .map(|m| {
                    let (these, rest) = y.split_at(xs.len() * m.rows);
                    y = rest;
                    these.chunks(m.rows).map(<[f32]>::to_vec).collect()
                })
                .collect(),
        )
    }

    /// Each of `ms` times each of `xs`, one row of results after another, in
    /// one submission; `jobs` has each matrix's kernel and weights.
    fn products(
        &self,
        st: &mut State,
        ms: &[QMatrix],
        jobs: &[(Kernel, vk::DescriptorSet)],
        xs: &[impl AsRef<[f32]>],
        users: Option<&[Vec<u32>]>,
    ) -> Option<Vec<f32>> {
        let (ntok, cols) = (xs.len(), ms[0].cols);
        let xn = ntok * cols;
        let count = |i: usize| users.map_or(ntok, |u| u[i].len());
        let yn: usize = ms.iter().enumerate().map(|(i, m)| count(i) * m.rows).sum();
        // The index lists go after x, the results after them.
        let input = xn + users.map_or(0, |u| u.iter().map(Vec::len).sum());
        if (input + yn) * 4 > self.max_range {
            return None;
        }
        let (up, _, upp) = self.grow(&mut st.up, input * 4, Kind::Up)?;
        let (work, set, _) = self.grow(&mut st.work, (input + yn) * 4, Kind::Local)?;
        let (down, _, downp) = self.grow(&mut st.down, yn * 4, Kind::Down)?;
        for (t, v) in xs.iter().enumerate() {
            let v = v.as_ref();
            assert_eq!(v.len(), cols);
            let at = unsafe { upp.cast::<f32>().add(t * cols) };
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), at, cols) };
        }
        for (at, &row) in (xn..).zip(users.into_iter().flatten().flatten()) {
            unsafe { upp.cast::<u32>().add(at).write(row) };
        }
        let ok = self
            .submit(|_| {
                self.copy(up, 0, work, 0, input * 4);
                self.barrier();
                self.bind(1, set);
                let (mut y_off, mut idx_off) = (input, xn);
                for (i, (m, &(kernel, w))) in ms.iter().zip(jobs).enumerate() {
                    let n = count(i);
                    let push = [
                        0,
                        m.rows,
                        cols,
                        m.row_bytes(),
                        n,
                        0,
                        users.map_or(NONE as usize, |_| idx_off),
                        y_off,
                        m.rows,
                    ]
                    .map(|v| v as u32);
                    self.bind(0, w);
                    let x = kernel.threads(m.rows);
                    self.dispatch(kernel.pipeline, &push, x, n.div_ceil(kernel.nt));
                    y_off += n * m.rows;
                    idx_off += n;
                }
                self.barrier();
                self.copy(work, input * 4, down, 0, yn * 4);
            })
            .and_then(|()| self.wait());
        if let Err(e) = ok {
            // A lost device or a driver error: let the CPU do these products.
            eprintln!("vulkan: {e}; running this product on the CPU");
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(downp.cast::<f32>(), yn) }.to_vec())
    }
}

/// A compute pipeline of `spv`, with constants 0, 1, ... set.
fn pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spv: &[u8],
    constants: &[u32],
) -> Result<vk::Pipeline, String> {
    let code =
        ash::util::read_spv(&mut std::io::Cursor::new(spv)).map_err(|e| format!("SPIR-V: {e}"))?;
    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
    }
    .map_err(err("shader module"))?;
    let entries: Vec<_> = (0..constants.len() as u32)
        .map(|i| {
            vk::SpecializationMapEntry::default()
                .constant_id(i)
                .offset(4 * i)
                .size(4)
        })
        .collect();
    let values: Vec<u8> = constants.iter().flat_map(|c| c.to_le_bytes()).collect();
    let info = vk::SpecializationInfo::default()
        .map_entries(&entries)
        .data(&values);
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    if !constants.is_empty() {
        stage = stage.specialization_info(&info);
    }
    let p = unsafe {
        device.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)],
            None,
        )
    };
    unsafe { device.destroy_shader_module(module, None) };
    Ok(p.map_err(|(_, e)| format!("compute pipeline: {e}"))?[0])
}

/// Destroys the instance if `init` returns early.
struct Fail<'a>(&'a ash::Instance);

impl Drop for Fail<'_> {
    fn drop(&mut self) {
        unsafe { self.0.destroy_instance(None) };
    }
}

impl Drop for Vulkan {
    fn drop(&mut self) {
        let st = self.st.get_mut().unwrap();
        let bufs: Vec<Buf> = st
            .weights
            .drain()
            .filter_map(|(_, b)| b)
            .chain(st.slots.drain())
            .chain(st.mirrors.drain().map(|m| m.1.buf))
            .chain(st.biases.drain().filter_map(|(_, b)| b))
            .chain(st.up.take())
            .chain(st.work.take())
            .chain(st.down.take())
            .collect();
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        for b in bufs {
            self.free(b);
        }
        unsafe {
            let d = &self.device;
            d.destroy_fence(self.fence, None);
            if let Some((pool, ..)) = self.stamps {
                d.destroy_query_pool(pool, None);
            }
            d.destroy_command_pool(self.cmd_pool, None);
            d.destroy_descriptor_pool(self.pool, None);
            let attention = self.st.get_mut().unwrap().attention.iter();
            let attention = attention.filter_map(|t| t.1.map(|t| t.pipeline));
            let tuned = self.tuned.iter().filter_map(|t| t.get().copied().flatten());
            for p in tuned
                .flat_map(|t| t.kernels.map(|k| k.pipeline))
                .chain(attention)
                .chain([self.act, self.sum])
            {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn quiet_stderr_hides_fd_2_and_restores_it() {
        let id = || unsafe {
            let mut st = std::mem::zeroed::<libc::stat>();
            libc::fstat(2, &mut st);
            (st.st_dev, st.st_ino)
        };
        let before = id();
        {
            let _quiet = QuietStderr::new();
            assert_ne!(id(), before);
        }
        assert_eq!(id(), before);
    }

    #[test]
    fn a_discrete_gpu_wins_and_a_slow_one_hides_no_other() {
        use vk::PhysicalDeviceType as T;
        let intel = (T::INTEGRATED_GPU, 0x8086);
        let amd = (T::INTEGRATED_GPU, 0x1002);
        let radeon = (T::DISCRETE_GPU, 0x1002);
        let soft = (T::CPU, 0x10005);
        for force in [false, true] {
            assert_eq!(choose(&[intel, radeon], false, force), Some(1));
            assert_eq!(choose(&[amd, radeon], false, force), Some(1));
        }
        assert_eq!(choose(&[intel, amd], false, false), Some(1));
        assert_eq!(choose(&[intel, amd], false, true), Some(0));
        assert_eq!(choose(&[intel], false, false), None);
        assert_eq!(choose(&[intel, soft], true, false), Some(1));
        assert_eq!(choose(&[soft], false, false), None);
    }

    #[test]
    fn integrated_single_token_matvec_stays_on_cpu() {
        assert!(!use_vulkan(true, 1));
        assert!(use_vulkan(true, 2));
        assert!(use_vulkan(false, 1));
    }

    #[test]
    fn slow_integrated_vulkan_requires_force() {
        assert!(SLOWER_THAN_CPU.contains(&0x5143));
        assert!(!force_integrated(&None));
        assert!(force_integrated(&Some("1".to_string())));
        assert!(force_integrated(&Some("force".to_string())));
        assert!(!force_integrated(&Some("0".to_string())));
    }

    /// A random-ish matrix of `ty` with sane scales.
    fn matrix(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let (be, bb) = ty.block().unwrap();
        let mut s = seed;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        };
        let mut data: Vec<u8> = (0..rows * cols / be * bb).map(|_| rnd()).collect();
        // f16 scales in [2^-8, 2^-7): exponent 7, random mantissa.
        let f16 = |r: u8| ((7u16 << 10) | ((r as u16) << 2)).to_le_bytes();
        for blk in data.chunks_mut(bb) {
            match ty {
                // E8M0: 2^-8 to 2^-5.
                GgmlType::MXFP4 => blk[0] = 119 + blk[0] % 4,
                GgmlType::Q4K | GgmlType::Q5K => {
                    let (a, b) = (f16(blk[0]), f16(blk[2]));
                    blk[..2].copy_from_slice(&a);
                    blk[2..4].copy_from_slice(&b);
                }
                _ => {
                    let a = f16(blk[0]);
                    blk[..2].copy_from_slice(&a);
                }
            }
        }
        data
    }

    fn check(v: &Vulkan, ty: GgmlType, rows: usize, cols: usize, ntok: usize) {
        // Weights are cached by address, as the GGUF map they come from lives
        // as long as the model; leak them so no later matrix reuses an address.
        let data = matrix(ty, rows, cols, (rows * 31 + cols * 7 + ntok) as u64).leak();
        let m = QMatrix::new(ty, rows, cols, data);
        let xs: Vec<Vec<f32>> = (0..ntok)
            .map(|t| {
                (0..cols)
                    .map(|c| (((c * 13 + t * 7) % 29) as f32 - 14.0) / 7.0)
                    .collect()
            })
            .collect();
        let got = v.matmul(&m, &xs).expect("vulkan matmul");
        assert_eq!(got.len(), ntok);
        let weights: Vec<Vec<f32>> = (0..rows).map(|r| m.row(r)).collect();
        for (t, (x, y)) in xs.iter().zip(&got).enumerate() {
            for (r, &g) in y.iter().enumerate() {
                let terms = weights[r].iter().zip(x).map(|(w, x)| w * x);
                let (want, size) = terms.fold((0.0f32, 0.0f32), |a, v| (a.0 + v, a.1 + v.abs()));
                // f32 sums in another order.
                let tol = 1e-5 * size + 1e-6;
                assert!(
                    (g - want).abs() <= tol,
                    "{ty:?} {rows}x{cols} token {t} row {r}: {g} vs {want}"
                );
            }
        }
    }

    /// Needs a Vulkan driver; skipped (passes) without one. CI machines have
    /// none, so run it locally, with `THETASPOOL_VULKAN=cpu` for llvmpipe, or
    /// `=1` on a Mac with MoltenVK.
    /// Kernels timed on a matrix, as outside tests, then the gate. Skipped
    /// (passes) without a Vulkan device.
    #[test]
    fn kernels_are_timed() {
        let Some(v) = Vulkan::new() else {
            eprintln!("no Vulkan device, skipping");
            return;
        };
        for (ty, _) in TYPES {
            let t = v.tuned(ty).expect("a kernel");
            assert!(t.kernels.iter().all(|k| k.lanes > 0 && k.nt > 0));
        }
        // Too little work to pay for a submission, then plenty.
        assert!(!v.faster(&[(GgmlType::Q8_0, 34)], 1));
        v.faster(&[(GgmlType::Q8_0, 1 << 30)], 64);
    }

    #[test]
    fn matvec_matches_cpu() {
        let Some(mut v) = Vulkan::with_shape(1, 1) else {
            eprintln!("no Vulkan device, skipping");
            return;
        };
        eprintln!("vulkan device: {}", v.name());
        for shape in [(1, 1), (16, 1), (64, 1), (1, 4), (4, 4), (16, 4), (64, 4)] {
            v.respecialize(shape);
            check_all(&v);
        }
    }

    fn check_all(v: &Vulkan) {
        for (ty, _) in TYPES {
            let (be, _) = ty.block().unwrap();
            for ntok in [1, 2, 3, 4, 5, 6, 7, 8, 9, 67] {
                check(v, ty, 37, be.max(96), ntok);
            }
            check(v, ty, 5, be * 7, 3);
            check(v, ty, 65, 2048, 9);
        }
        // More rows than a workgroup, and Q8_0 rows that start unaligned.
        check(v, GgmlType::Q8_0, 70_000, 32, 2);
        check(v, GgmlType::Q8_0, 5, 32 * 7, 2);
    }
}
