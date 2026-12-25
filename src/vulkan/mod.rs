//! Vulkan compute backend for GPUs without Metal or CUDA, such as Intel Iris
//! Xe and other integrated GPUs, ADR 17.
//!
//! The Vulkan loader (`vulkan-1.dll` / `libvulkan.so.1`) is opened at run
//! time through `ash`, so the build needs no Vulkan SDK and a machine without
//! a driver runs on the CPU. Shaders are GLSL (`matvec.comp`) compiled to
//! SPIR-V ahead of time with `just shaders`; the `.spv` files are checked in.
//!
//! This first step runs the trunk's matrix products (`Model::mm`) for Q8_0
//! and Q4_K weights; every other type, and the routed experts, stay on the
//! CPU. Weights are copied once into host-visible memory, which on an
//! integrated GPU is the same RAM the CPU uses. Each product waits for its
//! result, as the CUDA path's `matmul` does.

use crate::gguf::GgmlType;
use crate::quant::QMatrix;
use ash::vk;
use std::collections::HashMap;
use std::sync::Mutex;

/// Tokens per workgroup (`NT` in matvec.comp).
const NT: usize = 8;
/// Rows per dispatch dimension, the minimum `maxComputeWorkGroupCount`.
const MAX_GROUPS: usize = 65535;
/// Bytes past each weight matrix, so the shader's unaligned word reads at the
/// end of a Q8_0 row stay inside the buffer.
const PAD: usize = 16;

static Q8_0_SPV: &[u8] = include_bytes!("matvec_q8_0.spv");
static Q4K_SPV: &[u8] = include_bytes!("matvec_q4k.spv");

/// Weight types with a kernel, and their SPIR-V.
const TYPES: [(GgmlType, &[u8]); 2] = [(GgmlType::Q8_0, Q8_0_SPV), (GgmlType::Q4K, Q4K_SPV)];

/// A host-visible storage buffer, mapped for its whole life.
struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    size: usize,
    ptr: *mut u8,
}

struct State {
    /// Trunk weights by (address, length) of their bytes in the GGUF map;
    /// None when they did not fit the budget.
    weights: HashMap<(usize, usize), Option<Buf>>,
    weight_bytes: usize,
    /// Activations in and results out, grown as needed.
    x: Option<Buf>,
    y: Option<Buf>,
}

pub struct Vulkan {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    mem_type: u32,
    max_range: usize,
    budget: usize,
    /// On an integrated GPU, device-local allocations consume system RAM too.
    shared_budget: usize,
    integrated: bool,
    name: String,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipelines: Vec<(GgmlType, vk::Pipeline)>,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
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

impl Vulkan {
    /// The first usable GPU, preferring an integrated or discrete one; None
    /// without a loader, a device or a compute queue, or when
    /// `THETASPOOL_VULKAN=0`. Software devices (llvmpipe) are skipped unless
    /// `THETASPOOL_VULKAN=cpu`, which tests use.
    pub fn new() -> Option<Self> {
        let mode = env_flag("THETASPOOL_VULKAN");
        if mode.as_deref() == Some("0") {
            return None;
        }
        let quiet = mode.is_none();
        match unsafe {
            Self::init(
                mode.as_deref() == Some("cpu"),
                force_integrated(&mode),
                quiet,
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

/// A `map_err` for a failed call named `what`.
fn err(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |e| format!("{what}: {e}")
}

impl Vulkan {
    unsafe fn init(allow_cpu: bool, force_integrated: bool, quiet: bool) -> Result<Self, String> {
        #[cfg(unix)]
        let quiet = quiet.then(QuietStderr::new);
        #[cfg(not(unix))]
        let _ = quiet;
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"thetaspool")
            .api_version(vk::API_VERSION_1_1);
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
        }
        .map_err(err("create instance"))?;
        // From here on, `instance` is destroyed on error by `Fail`.
        let fail = Fail(&instance);
        let pds = unsafe { instance.enumerate_physical_devices() }.map_err(err("devices"))?;
        #[cfg(unix)]
        drop(quiet);
        let rank = |t: vk::PhysicalDeviceType| match t {
            vk::PhysicalDeviceType::INTEGRATED_GPU => Some(0),
            vk::PhysicalDeviceType::DISCRETE_GPU => Some(1),
            vk::PhysicalDeviceType::VIRTUAL_GPU => Some(2),
            vk::PhysicalDeviceType::CPU if allow_cpu => Some(3),
            _ => None,
        };
        let (pd, props, qf) = pds
            .iter()
            .filter_map(|&pd| {
                let props = unsafe { instance.get_physical_device_properties(pd) };
                if props.api_version < vk::API_VERSION_1_1 {
                    return None;
                }
                let r = rank(props.device_type)?;
                let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) }
                    .iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))?;
                Some((r, pd, props, qf as u32))
            })
            .min_by_key(|c| c.0)
            .map(|(_, pd, props, qf)| (pd, props, qf))
            .ok_or("no Vulkan GPU with a compute queue")?;
        let name = props
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let integrated = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        if integrated && SLOWER_THAN_CPU.contains(&props.vendor_id) && !force_integrated {
            return Err(format!(
                "{name}: this integrated GPU defaults to the faster CPU path; set THETASPOOL_VULKAN=1 to force Vulkan"
            ));
        }

        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf)
            .queue_priorities(&prio)];
        let device = unsafe {
            instance.create_device(
                pd,
                &vk::DeviceCreateInfo::default().queue_create_infos(&qci),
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
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(4)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                    None,
                )
                .map(|b| {
                    let bits = device.get_buffer_memory_requirements(b).memory_type_bits;
                    device.destroy_buffer(b, None);
                    bits
                })
                .unwrap_or(0)
        };
        // Host-visible, coherent memory; on an integrated GPU also device-local.
        let mp = unsafe { instance.get_physical_device_memory_properties(pd) };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let types = &mp.memory_types[..mp.memory_type_count as usize];
        let pick = |extra: vk::MemoryPropertyFlags| {
            types.iter().enumerate().position(|(i, t)| {
                usable & (1 << i) != 0 && t.property_flags.contains(want | extra)
            })
        };
        let Some(mem_type) = pick(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| pick(vk::MemoryPropertyFlags::empty()))
        else {
            unsafe { device.destroy_device(None) };
            return Err(format!(
                "{name}: no host-visible memory for storage buffers"
            ));
        };
        let mem_type = mem_type as u32;
        let heap = mp.memory_heaps[types[mem_type as usize].heap_index as usize].size as usize;
        // Trunk weights take at most THETASPOOL_VULKAN_GB, else a quarter of
        // the heap: on an integrated GPU that heap is the system RAM the
        // expert cache also needs.
        let budget = env_flag("THETASPOOL_VULKAN_GB")
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(heap / 4, |gb| (gb * 1e9) as usize);

        // Everything below belongs to `device`; on error, destroying the
        // device and instance is enough for a process that then runs on the CPU.
        let made = (|| -> Result<_, String> {
            let bindings: Vec<_> = (0..3)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = unsafe {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
            }
            .map_err(err("descriptor layout"))?;
            let pc = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(16)];
            let sl = [set_layout];
            let layout = unsafe {
                device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&sl)
                        .push_constant_ranges(&pc),
                    None,
                )
            }
            .map_err(err("pipeline layout"))?;
            let mut pipelines = Vec::new();
            for (ty, spv) in TYPES {
                let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))
                    .map_err(|e| format!("SPIR-V: {e}"))?;
                let module = unsafe {
                    device.create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(&code),
                        None,
                    )
                }
                .map_err(err("shader module"))?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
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
                let p = p.map_err(|(_, e)| format!("compute pipeline: {e}"))?;
                pipelines.push((ty, p[0]));
            }
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(3)];
            let pool = unsafe {
                device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
            }
            .map_err(err("descriptor pool"))?;
            let set = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&sl),
                )
            }
            .map_err(err("descriptor set"))?[0];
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
            Ok((
                set_layout, layout, pipelines, pool, set, cmd_pool, cmd, fence,
            ))
        })();
        let (set_layout, layout, pipelines, pool, set, cmd_pool, cmd, fence) = match made {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_device(None) };
                return Err(e);
            }
        };
        std::mem::forget(fail);
        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            mem_type,
            max_range: props.limits.max_storage_buffer_range as usize,
            budget,
            shared_budget: if integrated { budget } else { 0 },
            integrated,
            name,
            set_layout,
            layout,
            pipelines,
            pool,
            set,
            cmd_pool,
            cmd,
            fence,
            st: Mutex::new(State {
                weights: HashMap::new(),
                weight_bytes: 0,
                x: None,
                y: None,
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

    /// Whether a matrix has a kernel.
    pub fn supports(&self, m: &QMatrix) -> bool {
        m.cols.is_multiple_of(32)
            && m.data.len() + PAD <= self.max_range
            && self.pipelines.iter().any(|p| p.0 == m.ty)
    }

    fn alloc(&self, size: usize) -> Result<Buf, vk::Result> {
        let d = &self.device;
        let buf = unsafe {
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size as u64)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        if req.memory_type_bits & (1 << self.mem_type) == 0 {
            unsafe { d.destroy_buffer(buf, None) };
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        let mem = match unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(self.mem_type),
                None,
            )
        } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buf, None) };
                return Err(e);
            }
        };
        let mapped = unsafe {
            d.bind_buffer_memory(buf, mem, 0)
                .and_then(|()| d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))
        };
        match mapped {
            Ok(ptr) => Ok(Buf {
                buf,
                mem,
                size,
                ptr: ptr.cast(),
            }),
            Err(e) => {
                unsafe {
                    d.destroy_buffer(buf, None);
                    d.free_memory(mem, None);
                }
                Err(e)
            }
        }
    }

    fn free(&self, b: Buf) {
        unsafe {
            self.device.destroy_buffer(b.buf, None);
            self.device.free_memory(b.mem, None);
        }
    }

    /// `slot` grown to at least `size` bytes.
    fn scratch(&self, slot: &mut Option<Buf>, size: usize) -> Option<vk::Buffer> {
        if slot.as_ref().is_none_or(|b| b.size < size) {
            if let Some(b) = slot.take() {
                self.free(b);
            }
            *slot = Some(self.alloc(size.next_power_of_two()).ok()?);
        }
        slot.as_ref().map(|b| b.buf)
    }

    /// `m` times each of `xs`, waiting for the result; None when `m` has no
    /// kernel or its weights do not fit.
    pub fn matmul(&self, m: &QMatrix, xs: &[impl AsRef<[f32]>]) -> Option<Vec<Vec<f32>>> {
        // On integrated GPUs, one-token decoding does not amortise Vulkan's
        // command submission and fence wait. Let the CPU's SIMD matvec handle
        // it; retain Vulkan for batched prompt work.
        if !self.supports(m) || xs.is_empty() || !use_vulkan(self.integrated, xs.len()) {
            return None;
        }
        let pipeline = self.pipelines.iter().find(|p| p.0 == m.ty)?.1;
        let ntok = xs.len();
        let (xn, yn) = (ntok * m.cols * 4, ntok * m.rows * 4);
        if xn > self.max_range || yn > self.max_range {
            return None;
        }
        let mut st = self.st.lock().unwrap();
        let st = &mut *st;

        let key = (m.data.as_ptr() as usize, m.data.len());
        if !st.weights.contains_key(&key) {
            let size = m.data.len() + PAD;
            let b = (st.weight_bytes + size <= self.budget)
                .then(|| self.alloc(size).ok())
                .flatten();
            if let Some(b) = &b {
                unsafe {
                    std::ptr::copy_nonoverlapping(m.data.as_ptr(), b.ptr, m.data.len());
                    std::ptr::write_bytes(b.ptr.add(m.data.len()), 0, PAD);
                }
                st.weight_bytes += size;
            }
            st.weights.insert(key, b);
        }
        let w = st.weights[&key].as_ref()?.buf;
        let x = self.scratch(&mut st.x, xn)?;
        let y = self.scratch(&mut st.y, yn)?;

        let xp = st.x.as_ref().unwrap().ptr.cast::<f32>();
        for (t, v) in xs.iter().enumerate() {
            let v = v.as_ref();
            assert_eq!(v.len(), m.cols);
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), xp.add(t * m.cols), m.cols) };
        }

        let infos = [w, x, y].map(|b| {
            [vk::DescriptorBufferInfo::default()
                .buffer(b)
                .offset(0)
                .range(vk::WHOLE_SIZE)]
        });
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        let push: [u32; 4] = [
            m.rows as u32,
            m.cols as u32,
            m.row_bytes() as u32,
            ntok as u32,
        ];
        let push: Vec<u8> = push.iter().flat_map(|v| v.to_le_bytes()).collect();
        let gx = m.rows.min(MAX_GROUPS) as u32;
        let gz = m.rows.div_ceil(MAX_GROUPS) as u32;
        let gy = ntok.div_ceil(NT) as u32;
        let d = &self.device;
        let ok = unsafe {
            d.update_descriptor_sets(&writes, &[]);
            let c = self.cmd;
            d.begin_command_buffer(
                c,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .and_then(|()| {
                d.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_bind_descriptor_sets(
                    c,
                    vk::PipelineBindPoint::COMPUTE,
                    self.layout,
                    0,
                    &[self.set],
                    &[],
                );
                d.cmd_push_constants(c, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(c, gx, gy, gz);
                // Make the results visible to the CPU's reads below.
                let mb = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(
                    c,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &mb,
                    &[],
                    &[],
                );
                d.end_command_buffer(c)
            })
            .and_then(|()| {
                let cbs = [c];
                d.queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cbs)],
                    self.fence,
                )
            })
            .and_then(|()| d.wait_for_fences(&[self.fence], true, u64::MAX))
            .and_then(|()| d.reset_fences(&[self.fence]))
        };
        if let Err(e) = ok {
            // A lost device or a driver error: let the CPU do this product.
            eprintln!("vulkan: {e}; running this product on the CPU");
            return None;
        }
        let yp = st.y.as_ref().unwrap().ptr.cast::<f32>();
        let out = unsafe { std::slice::from_raw_parts(yp, ntok * m.rows) };
        Some(out.chunks(m.rows).map(<[f32]>::to_vec).collect())
    }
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
            .chain(st.x.take())
            .chain(st.y.take())
            .collect();
        unsafe {
            let d = &self.device;
            let _ = d.device_wait_idle();
            for b in bufs {
                d.destroy_buffer(b.buf, None);
                d.free_memory(b.mem, None);
            }
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.cmd_pool, None);
            d.destroy_descriptor_pool(self.pool, None);
            for &(_, p) in &self.pipelines {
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

    /// A random-ish matrix of `ty` with sane f16 scales.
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
                GgmlType::Q8_0 => {
                    let a = f16(blk[0]);
                    blk[..2].copy_from_slice(&a);
                }
                GgmlType::Q4K => {
                    let (a, b) = (f16(blk[0]), f16(blk[2]));
                    blk[..2].copy_from_slice(&a);
                    blk[2..4].copy_from_slice(&b);
                }
                _ => unreachable!(),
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
        for (t, (x, y)) in xs.iter().zip(&got).enumerate() {
            for (r, &g) in y.iter().enumerate() {
                let want: f32 = m.row(r).iter().zip(x).map(|(w, x)| w * x).sum();
                let tol = 1e-3 * (1.0 + want.abs());
                assert!(
                    (g - want).abs() <= tol,
                    "{ty:?} {rows}x{cols} token {t} row {r}: {g} vs {want}"
                );
            }
        }
    }

    /// Needs a Vulkan driver; skipped (passes) without one. CI machines have
    /// none, so run it locally, with `THETASPOOL_VULKAN=cpu` for llvmpipe.
    #[test]
    fn matvec_matches_cpu() {
        let Some(v) = Vulkan::new() else {
            eprintln!("no Vulkan device, skipping");
            return;
        };
        eprintln!("vulkan device: {}", v.name());
        for ntok in [1, 3, 8, 13] {
            // Integrated GPUs leave one-token products to the CPU.
            if !use_vulkan(v.integrated, ntok) {
                continue;
            }
            check(&v, GgmlType::Q8_0, 37, 96, ntok);
            check(&v, GgmlType::Q8_0, 64, 2048, ntok);
            check(&v, GgmlType::Q4K, 37, 256, ntok);
            check(&v, GgmlType::Q4K, 64, 2048, ntok);
        }
        // More rows than one dispatch dimension holds.
        check(&v, GgmlType::Q8_0, MAX_GROUPS + 3, 32, 2);
        // An odd number of Q8_0 blocks, so rows start unaligned.
        check(&v, GgmlType::Q8_0, 5, 32 * 7, 2);
    }
}
