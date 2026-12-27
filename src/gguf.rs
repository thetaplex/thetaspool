//! GGUF (v2/v3) header reader: metadata and tensor table.
//!
//! Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

use crate::quant::{QMatrix, dequant_block};
use memmap2::Mmap;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{self, BufReader, Read};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// GGML tensor types this crate knows the block layout of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    IQ2XXS,
    IQ2XS,
    IQ3XXS,
    IQ1S,
    IQ4NL,
    IQ3S,
    IQ2S,
    IQ4XS,
    IQ1M,
    MXFP4,
    Other(u32),
}

impl GgmlType {
    pub fn from_id(id: u32) -> Self {
        use GgmlType::*;
        match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            16 => IQ2XXS,
            17 => IQ2XS,
            18 => IQ3XXS,
            19 => IQ1S,
            20 => IQ4NL,
            21 => IQ3S,
            22 => IQ2S,
            23 => IQ4XS,
            29 => IQ1M,
            30 => BF16,
            39 => MXFP4,
            x => Other(x),
        }
    }

    /// (elements per block, bytes per block).
    pub fn block(self) -> Option<(usize, usize)> {
        use GgmlType::*;
        Some(match self {
            F32 => (1, 4),
            F16 | BF16 => (1, 2),
            Q4_0 | IQ4NL => (32, 18),
            Q4_1 => (32, 20),
            Q5_0 => (32, 22),
            Q5_1 => (32, 24),
            Q8_0 => (32, 34),
            MXFP4 => (32, 17),
            Q2K => (256, 84),
            Q3K | IQ3S => (256, 110),
            Q4K => (256, 144),
            Q5K => (256, 176),
            Q6K => (256, 210),
            Q8K => (256, 292),
            // I64: an EAGLE-3 draft model's token map.
            Other(27) => (1, 8),
            IQ2XXS => (256, 66),
            IQ2XS => (256, 74),
            IQ3XXS => (256, 98),
            IQ1S => (256, 50),
            IQ2S => (256, 82),
            IQ4XS => (256, 136),
            IQ1M => (256, 56),
            Other(_) => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub shard: usize,
    pub ty: GgmlType,
    /// ggml order: `dims[0]` is the contiguous (row) length.
    pub dims: Vec<u64>,
    /// Absolute offset in the shard file.
    pub offset: u64,
    pub nbytes: u64,
    /// Offset in `Gguf::trunk_copy` when copied into private memory.
    pub copied: Option<usize>,
}

/// Whether `name` holds a layer's routed expert weights, which are streamed an
/// expert at a time. Their biases are trunk tensors: every pass reads them.
fn is_expert_weight(name: &str) -> bool {
    name.strip_suffix("_exps.weight").is_some_and(|n| {
        [".ffn_gate", ".ffn_up", ".ffn_down", ".ffn_gate_up"]
            .iter()
            .any(|p| n.ends_with(p))
    })
}

/// Bytes a copy takes out of a file map before it gives those pages back, so
/// that loading never holds much more than one of the two.
pub(crate) const PIECE: usize = 64 << 20;

/// Take `map[start..start + len]` out of this process's memory; a later read
/// faults the same bytes back in from the file or its cache. `map` must be a
/// read-only file map: on private memory this would lose what it holds.
/// Elsewhere than Windows and Linux it does nothing.
#[allow(unused_variables)]
fn drop_pages(map: &Mmap, start: usize, len: usize) {
    let part = &map[start..start + len];
    #[cfg(windows)]
    if !part.is_empty() {
        // Unlocking pages that are not locked takes them out of the working
        // set and reports ERROR_NOT_LOCKED (documented for VirtualUnlock).
        // SAFETY: `part` is mapped; no memory changes.
        unsafe {
            windows_sys::Win32::System::Memory::VirtualUnlock(part.as_ptr().cast(), part.len())
        };
    }
    #[cfg(target_os = "linux")]
    if !part.is_empty() {
        // SAFETY: a shared read-only file map reads the same after DONTNEED.
        let _ =
            unsafe { map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, start, len) };
    }
}

pub struct Gguf {
    pub shards: Vec<PathBuf>,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, GgufTensor>,
    maps: Vec<Mmap>,
    trunk_copy: Option<Mmap>,
    /// A trunk tensor that the model holds in its own form.
    held: Option<String>,
    /// The shards, for [`Self::row`] once [`Self::unmap`] dropped the maps.
    files: Vec<std::fs::File>,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

struct R<T: Read> {
    r: T,
    pos: u64,
}

impl<T: Read> R<T> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        self.pos += N as u64;
        Ok(b)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()?;
        if n > 1 << 24 {
            return Err(bad(format!("string of {n} bytes")));
        }
        let mut b = vec![0u8; n as usize];
        self.r.read_exact(&mut b)?;
        self.pos += n;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn value(&mut self, ty: u32) -> io::Result<Value> {
        Ok(match ty {
            0 => json!(self.bytes::<1>()?[0]),
            1 => json!(self.bytes::<1>()?[0] as i8),
            2 => json!(u16::from_le_bytes(self.bytes()?)),
            3 => json!(i16::from_le_bytes(self.bytes()?)),
            4 => json!(self.u32()?),
            5 => json!(i32::from_le_bytes(self.bytes()?)),
            6 => json!(f32::from_le_bytes(self.bytes()?)),
            7 => json!(self.bytes::<1>()?[0] != 0),
            8 => json!(self.string()?),
            9 => {
                let ty = self.u32()?;
                let n = self.u64()?;
                if n > 1 << 26 {
                    return Err(bad(format!("array of {n} items")));
                }
                Value::Array((0..n).map(|_| self.value(ty)).collect::<io::Result<_>>()?)
            }
            10 => json!(self.u64()?),
            11 => json!(i64::from_le_bytes(self.bytes()?)),
            12 => json!(f64::from_le_bytes(self.bytes()?)),
            t => return Err(bad(format!("unknown metadata type {t}"))),
        })
    }
}

/// Parse one GGUF file's header. Returns (metadata, tensors with absolute offsets).
pub fn read_header(
    path: &Path,
    shard: usize,
) -> io::Result<(HashMap<String, Value>, HashMap<String, GgufTensor>)> {
    let f = std::fs::File::open(path)?;
    let mut r = R {
        r: BufReader::with_capacity(1 << 20, f),
        pos: 0,
    };
    if &r.bytes::<4>()? != b"GGUF" {
        return Err(bad(format!("{}: not a GGUF file", path.display())));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(bad(format!("{}: GGUF version {version}", path.display())));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    let mut meta = HashMap::new();
    for _ in 0..n_kv {
        let k = r.string()?;
        let ty = r.u32()?;
        meta.insert(k, r.value(ty)?);
    }
    let mut infos = Vec::new();
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()?;
        let dims = (0..nd).map(|_| r.u64()).collect::<io::Result<Vec<_>>>()?;
        let ty = GgmlType::from_id(r.u32()?);
        let off = r.u64()?;
        infos.push((name, dims, ty, off));
    }
    let align = meta
        .get("general.alignment")
        .and_then(Value::as_u64)
        .unwrap_or(32);
    if align == 0 {
        return Err(bad(format!("{}: general.alignment is 0", path.display())));
    }
    let data = r.pos.div_ceil(align) * align;
    let mut tensors = HashMap::new();
    for (name, dims, ty, off) in infos {
        let n: u64 = dims.iter().product();
        let nbytes = match ty.block() {
            Some((be, bb)) => n / be as u64 * bb as u64,
            None => return Err(bad(format!("{name}: unsupported ggml type {ty:?}"))),
        };
        let offset = data + off;
        // A header-only download is shorter than the file: only check when complete.
        tensors.insert(
            name,
            GgufTensor {
                shard,
                ty,
                dims,
                offset,
                nbytes,
                copied: None,
            },
        );
    }
    Ok((meta, tensors))
}

/// The base name of a split part (`X-00001-of-00003.gguf` -> `X`), or of a single file.
fn split_base(name: &str) -> &str {
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    let b = stem.as_bytes();
    // "-NNNNN-of-NNNNN" is 15 bytes. Compare bytes: a str slice inside a
    // multi-byte character panics. The cut is at an ASCII '-', a boundary.
    let n = b.len();
    if n > 15
        && b[n - 15] == b'-'
        && &b[n - 9..n - 6] == b"-of"
        && b[n - 14..n - 9].iter().all(u8::is_ascii_digit)
        && b[n - 5..].iter().all(u8::is_ascii_digit)
    {
        &stem[..n - 15]
    } else {
        stem
    }
}

/// Companion files in a model repo (draft model, vision projector) are not models.
pub(crate) fn is_companion(name: &str) -> bool {
    ["mtp-", "eagle3-", "mmproj-"]
        .iter()
        .any(|p| name.starts_with(p))
}

/// The Hugging Face hub cache: `$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`.
fn hf_cache() -> Option<PathBuf> {
    let env = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    env("HF_HUB_CACHE")
        .or_else(|| env("HF_HOME").map(|h| h.join("hub")))
        .or_else(|| {
            env("HOME")
                .or_else(|| env("USERPROFILE"))
                .map(|h| h.join(".cache/huggingface/hub"))
        })
}

/// Snapshot directory of a Hugging Face repo in the local hub cache, if cached.
pub(crate) fn hf_snapshot(owner: &str, name: &str) -> io::Result<Option<PathBuf>> {
    let Some(root) = hf_cache()
        .map(|c| c.join(format!("models--{owner}--{name}")))
        .filter(|r| r.is_dir())
    else {
        return Ok(None);
    };
    // The snapshot `refs/main` points at, else any snapshot.
    let main = std::fs::read_to_string(root.join("refs/main")).ok();
    let snap = match main.map(|h| root.join("snapshots").join(h.trim())) {
        Some(p) if p.is_dir() => p,
        _ => std::fs::read_dir(root.join("snapshots"))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| p.is_dir())
            .ok_or_else(|| bad(format!("{owner}/{name}: no snapshot in the cache")))?,
    };
    Ok(Some(snap))
}

/// The config entry for `spec`. Only a possible name reads the config, so a
/// broken file cannot affect paths or `owner/repo`.
fn short_name(spec: &Path) -> io::Result<Option<crate::registry::Entry>> {
    let Some(s) = spec.to_str().filter(|s| crate::registry::is_name(s)) else {
        return Ok(None);
    };
    Ok(crate::registry::find(&crate::registry::load()?, s).cloned())
}

/// The files of one model, from any of:
/// - a `.gguf` file (a split part brings its sibling parts),
/// - a folder holding one model (one file or one split set),
/// - a short name from the config file (in `~/.thetaspool/models/<name>` or the hub cache),
/// - a Hugging Face repo already downloaded to the hub cache, `owner/repo`,
///   with `:QUANT` to pick a file when the repo has several (`owner/repo:Q4_K_M`).
pub fn resolve(spec: &Path) -> io::Result<Vec<PathBuf>> {
    let (dir, quant) = if spec.is_file() {
        let name = spec
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        let base = split_base(&name);
        if base.len() + 5 == name.len() {
            return Ok(vec![spec.to_path_buf()]);
        }
        let dir = spec.parent().map_or(PathBuf::from("."), Path::to_path_buf);
        let dir = if dir.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            dir
        };
        let parts = gguf_files(&dir)?
            .into_iter()
            .filter(|p| split_base(&p.file_name().unwrap().to_string_lossy()) == base)
            .collect();
        return Ok(parts);
    } else if spec.is_dir() {
        (spec.to_path_buf(), None)
    } else if let Some(e) = short_name(spec)? {
        if let Some(dir) = crate::registry::models_dir()
            .map(|d| d.join(&e.name))
            .filter(|d| d.is_dir())
        {
            (dir, Some(e.quant.to_string()))
        } else if let Some((owner, name)) = e.repo.split_once('/')
            && let Some(snap) = hf_snapshot(owner, name)?
        {
            (snap, Some(e.quant.to_string()))
        } else {
            return Err(bad(format!(
                "{} is not downloaded: run `thetaspool pull {}`",
                e.name, e.name
            )));
        }
    } else {
        let s = spec.to_string_lossy();
        let (repo, quant) = match s.split_once(':') {
            Some((r, q)) => (r.to_string(), Some(q.to_string())),
            None => (s.to_string(), None),
        };
        let Some((owner, name)) = repo
            .split_once('/')
            .filter(|(o, n)| !o.is_empty() && !n.is_empty() && !n.contains('/'))
        else {
            return Err(bad(format!(
                "{s}: no such file, folder or short name (`thetaspool list` shows the names)"
            )));
        };
        let snap = hf_snapshot(owner, name)?.ok_or_else(|| {
            bad(format!(
                "{s}: not a file or folder, and {repo} is not in the Hugging Face cache \
                 (download it with `hf download {repo}`)"
            ))
        })?;
        (snap, quant)
    };
    let mut sets: std::collections::BTreeMap<String, Vec<PathBuf>> = Default::default();
    for p in gguf_files(&dir)? {
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if is_companion(&name) {
            continue;
        }
        if let Some(q) = &quant
            && !name.to_lowercase().contains(&q.to_lowercase())
        {
            continue;
        }
        sets.entry(split_base(&name).to_string())
            .or_default()
            .push(p);
    }
    match sets.len() {
        1 => Ok(sets.into_values().next().unwrap()),
        0 => Err(bad(format!(
            "no model .gguf in {}{}",
            spec.display(),
            quant.map_or(String::new(), |q| format!(" matching {q:?}"))
        ))),
        _ => Err(bad(format!(
            "{} holds several models ({}); pick one with :QUANT or pass a file",
            spec.display(),
            sets.keys().cloned().collect::<Vec<_>>().join(", ")
        ))),
    }
}

/// The `.gguf` files in `dir`, sorted, skipping hidden files.
fn gguf_files(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| !n.to_string_lossy().starts_with('.'))
        })
        .collect();
    v.sort();
    Ok(v)
}

/// The draft model file next to the files of a model of architecture `arch`:
/// `eagle3-*.gguf` for gpt-oss, else `mtp-*.gguf`.
pub fn find_mtp(shards: &[PathBuf], arch: &str) -> io::Result<PathBuf> {
    let prefix = if arch == "gpt-oss" { "eagle3-" } else { "mtp-" };
    let dir = shards.first().and_then(|p| p.parent());
    dir.map(gguf_files)
        .transpose()?
        .into_iter()
        .flatten()
        .find(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with(prefix))
        })
        .ok_or_else(|| {
            bad(format!(
                "--mtp: no {prefix}*.gguf next to the model; `thetaspool pull <name> --mtp` gets it"
            ))
        })
}

impl Gguf {
    /// Open a (possibly split) GGUF model from a shard path or a directory.
    pub fn open(path: &Path) -> io::Result<Self> {
        let g = Self::open_header(path)?;
        for (name, t) in &g.tensors {
            if t.offset + t.nbytes > g.maps[t.shard].len() as u64 {
                return Err(bad(format!(
                    "{name} runs past the end of {} (incomplete download?)",
                    g.shards[t.shard].display()
                )));
            }
        }
        #[cfg(target_os = "linux")]
        g.prefetch_trunk(None);
        Ok(g)
    }

    /// Whether `name` is a trunk tensor (read for every token, unlike experts
    /// and embedding tables read a row at a time).
    pub fn is_trunk(&self, name: &str) -> bool {
        self.held.as_deref() != Some(name)
            && !is_expert_weight(name)
            && !name.ends_with("per_layer_token_embd.weight")
            // An input embedding, unless it doubles as the output matrix.
            && name
                .strip_suffix("token_embd.weight")
                .is_none_or(|p| !self.tensors.contains_key(&format!("{p}output.weight")))
    }

    /// `name` is held in memory in another form: no longer keep its file
    /// bytes in RAM with the trunk.
    pub fn hold_elsewhere(&mut self, name: &str) {
        self.held = Some(name.to_string());
    }

    /// The bytes `part` of `name`'s data in the file will not be read again,
    /// or rarely: stop holding their pages.
    pub fn release(&self, name: &str, part: Range<usize>) {
        if let Some(t) = self.tensors.get(name)
            && let Some(map) = self.maps.get(t.shard)
        {
            let end = (part.end as u64).min(t.nbytes) as usize;
            let start = part.start.min(end);
            drop_pages(map, t.offset as usize + start, end - start);
        }
    }

    /// Page-aligned `(shard, start, end)` byte ranges of the trunk tensors
    /// (those every token reads), optionally of one shard only.
    #[cfg(unix)]
    fn trunk_ranges(&self, only_shard: Option<usize>) -> Vec<(usize, usize, usize)> {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page = if page > 0 { page as usize } else { 4096 };
        let mut v = Vec::new();
        for (name, t) in &self.tensors {
            if only_shard.is_some_and(|s| t.shard != s) || t.nbytes == 0 || !self.is_trunk(name) {
                continue;
            }
            let start = (t.offset as usize / page) * page;
            let end = ((t.offset + t.nbytes) as usize)
                .div_ceil(page)
                .saturating_mul(page)
                .min(self.maps[t.shard].len());
            if end > start {
                v.push((t.shard, start, end));
            }
        }
        v
    }

    /// Prefetch trunk tensors so fault-time readahead does not pull in
    /// neighbouring expert data, without disabling reclaim recency.
    #[cfg(target_os = "linux")]
    fn prefetch_trunk(&self, only_shard: Option<usize>) {
        for (shard, start, end) in self.trunk_ranges(only_shard) {
            let _ = self.maps[shard].advise_range(memmap2::Advice::WillNeed, start, end - start);
        }
    }

    /// Bring `ranges` into the page cache with large reads in file order:
    /// left to `mlock`, the maps advised random fault them in 16 KB at a time.
    /// A read that fails is left to the fault.
    #[cfg(target_os = "macos")]
    fn read_in(&self, ranges: Vec<(usize, usize, usize)>) {
        use std::os::unix::fs::FileExt;
        const CHUNK: usize = 4 << 20;
        let Ok(files) = (self.shards.iter())
            .map(std::fs::File::open)
            .collect::<io::Result<Vec<_>>>()
        else {
            return;
        };
        let chunks: Vec<(usize, usize, usize)> = merged(ranges)
            .into_iter()
            .flat_map(|(shard, start, end)| {
                (start..end)
                    .step_by(CHUNK)
                    .map(move |at| (shard, at, CHUNK.min(end - at)))
            })
            .collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let mut buf = vec![0u8; CHUNK];
                    while let Some(&(shard, at, len)) =
                        chunks.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        let _ = files[shard].read_exact_at(&mut buf[..len], at as u64);
                    }
                });
            }
        });
    }

    /// Lock the trunk tensors in RAM and return the bytes locked. Under memory
    /// pressure the page cache evicts trunk pages and reads them again for
    /// every token; locked pages stay. May need a higher `RLIMIT_MEMLOCK`
    /// (`ulimit -l`). On failure nothing stays locked.
    #[cfg(unix)]
    pub fn lock_trunk(&self) -> io::Result<u64> {
        let mut done: Vec<(*const u8, usize)> = Vec::new();
        let ranges = self.trunk_ranges(None);
        #[cfg(target_os = "macos")]
        self.read_in(ranges.clone());
        for (shard, start, end) in ranges {
            let ptr = unsafe { self.maps[shard].as_ptr().add(start) };
            if unsafe { libc::mlock(ptr.cast(), end - start) } != 0 {
                let e = io::Error::last_os_error();
                for (p, n) in done {
                    unsafe { libc::munlock(p.cast(), n) };
                }
                return Err(e);
            }
            done.push((ptr, end - start));
        }
        Ok(done.iter().map(|&(_, n)| n as u64).sum())
    }

    #[cfg(not(unix))]
    pub fn lock_trunk(&self) -> io::Result<u64> {
        Ok(0)
    }

    /// Copy the trunk tensors into private anonymous memory and return the
    /// bytes copied. Keeps the trunk in private memory the OS cannot drop and
    /// re-read from the file; used when [`Self::lock_trunk`] fails or is
    /// unsupported; needs no permission. The file's pages are released as
    /// they are copied (see [`Self::release`]).
    pub fn copy_trunk(&mut self) -> io::Result<u64> {
        if self.trunk_copy.is_some() {
            return Ok(0);
        }
        let mut names: Vec<String> = self
            .tensors
            .iter()
            .filter(|(n, t)| t.nbytes > 0 && self.is_trunk(n))
            .map(|(n, _)| n.clone())
            .collect();
        names.sort();
        let mut plan: Vec<(String, usize, usize)> = Vec::with_capacity(names.len());
        let mut total = 0usize;
        let mut copied = 0u64;
        for name in names {
            let nbytes = self.tensors[&name].nbytes;
            let len = nbytes as usize;
            let off = total.next_multiple_of(64);
            total = off + len;
            copied += nbytes;
            plan.push((name, off, len));
        }
        if total == 0 {
            return Ok(0);
        }
        let mut buf = memmap2::MmapMut::map_anon(total)?;
        for (name, off, len) in &plan {
            let t = &self.tensors[name];
            let src = &self.maps[t.shard][t.offset as usize..(t.offset + t.nbytes) as usize];
            for (i, (to, from)) in buf[*off..*off + *len]
                .chunks_mut(PIECE)
                .zip(src.chunks(PIECE))
                .enumerate()
            {
                to.copy_from_slice(from);
                self.release(name, i * PIECE..i * PIECE + from.len());
            }
        }
        self.trunk_copy = Some(buf.make_read_only()?);
        for (name, off, _) in plan {
            if let Some(t) = self.tensors.get_mut(&name) {
                t.copied = Some(off);
            }
        }
        Ok(copied)
    }

    /// Open a model: see [`resolve`] for what `path` may be.
    ///
    /// Like `open`, without checking that tensor data is present (for inspecting partial files).
    pub fn open_header(path: &Path) -> io::Result<Self> {
        let shards = resolve(path)?;
        let mut meta = HashMap::new();
        let mut tensors = HashMap::new();
        for (i, p) in shards.iter().enumerate() {
            let (m, t) = read_header(p, i)?;
            for (k, v) in m {
                meta.entry(k).or_insert(v);
            }
            tensors.extend(t);
        }
        let maps = shards.iter().map(|p| map(p)).collect::<io::Result<_>>()?;
        Ok(Self {
            shards,
            meta,
            tensors,
            maps,
            trunk_copy: None,
            held: None,
            files: Vec::new(),
        })
    }

    /// Add the tensors of another file that this model lacks (the separate
    /// draft model file). An EAGLE-3 file names its tensors as a model does, so
    /// they get the prefix `eagle3.`. Returns that file's metadata.
    pub fn add(&mut self, path: &Path) -> io::Result<HashMap<String, Value>> {
        let shard = self.shards.len();
        let (meta, tensors) = read_header(path, shard)?;
        let m = map(path)?;
        let prefix = match meta.get("general.architecture").and_then(Value::as_str) {
            Some("eagle3") => "eagle3.",
            _ => "",
        };
        for (name, t) in tensors {
            if t.offset + t.nbytes > m.len() as u64 {
                return Err(bad(format!(
                    "{name} runs past the end of {}",
                    path.display()
                )));
            }
            self.tensors.entry(format!("{prefix}{name}")).or_insert(t);
        }
        self.shards.push(path.to_path_buf());
        self.maps.push(m);
        #[cfg(target_os = "linux")]
        self.prefetch_trunk(Some(shard));
        Ok(meta)
    }

    pub fn get(&self, name: &str) -> io::Result<&GgufTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| bad(format!("missing tensor {name}")))
    }

    pub fn bytes(&self, name: &str) -> io::Result<&[u8]> {
        let t = self.get(name)?;
        if t.nbytes == 0 {
            return Ok(&[]);
        }
        if let (Some(o), Some(copy)) = (t.copied, &self.trunk_copy) {
            return Ok(&copy[o..o + t.nbytes as usize]);
        }
        let map = self
            .maps
            .get(t.shard)
            .ok_or_else(|| bad(format!("{name} is no longer mapped")))?;
        Ok(&map[t.offset as usize..(t.offset + t.nbytes) as usize])
    }

    /// Row `r` of a 2-D tensor as f32, from memory or, after [`Self::unmap`],
    /// from the file.
    pub fn row(&self, name: &str, r: usize) -> io::Result<Vec<f32>> {
        let t = self.get(name)?;
        if t.copied.is_some() || !self.maps.is_empty() {
            return Ok(self.matrix(name)?.row(r));
        }
        let cols = t.dims[0] as usize;
        let rows = (t.dims.iter().product::<u64>() / t.dims[0]) as usize;
        if r >= rows {
            return Err(bad(format!("{name} has no row {r}")));
        }
        let mut b = vec![0u8; t.nbytes as usize / rows];
        let offset = t.offset + (r * b.len()) as u64;
        read_at(&self.files[t.shard], &mut b, offset)?;
        Ok(QMatrix::new(t.ty, 1, cols, &b).row(0))
    }

    /// Drop the file maps, if nothing is read through them from here on. Call
    /// after [`Self::copy_trunk`]; returns whether the maps are gone. Every
    /// tensor must be in that copy, held in another form, `streamed` by the
    /// expert cache, or an embedding table read by rows ([`Self::row`], and
    /// the expert cache's `read_rows`): if one is not, this fails and the
    /// maps stay.
    ///
    /// Windows only: while a shard is mapped, its uncached reads go nearly one
    /// at a time (measured with the expert cache: 1.2 GB/s instead of 3.6, and
    /// 1.8 ms instead of 0.9 ms for one expert). Open the files for those
    /// reads ([`crate::io::DirectFile`]) before calling this: opened after it,
    /// next to the buffered handles this opens, they stay as slow.
    pub fn unmap(&mut self, streamed: impl Fn(&str) -> bool) -> io::Result<bool> {
        if !cfg!(windows) || self.trunk_copy.is_none() {
            return Ok(false);
        }
        let missing = self
            .tensors
            .iter()
            .filter(|(n, t)| {
                t.copied.is_none()
                    && t.nbytes > 0
                    && self.held.as_deref() != Some(n)
                    && !n.ends_with("token_embd.weight")
                    && !streamed(n)
            })
            .map(|(n, _)| n)
            .min();
        if let Some(name) = missing {
            return Err(bad(format!("{name} is only in the mapped file")));
        }
        // In this order: a handle opened while the file is mapped keeps reads
        // one at a time for as long as it is open, maps or no maps.
        self.maps.clear();
        match self.shards.iter().map(std::fs::File::open).collect() {
            Ok(files) => self.files = files,
            Err(e) => {
                // Without them rows cannot be read: map the shards again.
                self.maps = self
                    .shards
                    .iter()
                    .map(|p| map(p))
                    .collect::<io::Result<_>>()?;
                return Err(e);
            }
        }
        Ok(true)
    }

    /// A 2-D tensor as a matrix: ggml `[cols, rows]`.
    pub fn matrix(&self, name: &str) -> io::Result<QMatrix<'_>> {
        let t = self.get(name)?;
        let cols = t.dims[0] as usize;
        let rows = (t.dims.iter().product::<u64>() / t.dims[0]) as usize;
        Ok(QMatrix::new(t.ty, rows, cols, self.bytes(name)?))
    }

    /// Any tensor dequantised to f32 (norm weights, biases, small vectors).
    pub fn f32s(&self, name: &str) -> io::Result<Vec<f32>> {
        let t = self.get(name)?;
        let (be, bb) = t.ty.block().unwrap();
        let n = t.dims.iter().product::<u64>() as usize;
        let mut out = vec![0.0; n];
        for (b, o) in self
            .bytes(name)?
            .chunks_exact(bb)
            .zip(out.chunks_exact_mut(be))
        {
            dequant_block(t.ty, b, o);
        }
        Ok(out)
    }

    pub fn meta_u64(&self, key: &str) -> io::Result<u64> {
        self.meta
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| bad(format!("missing metadata {key}")))
    }

    pub fn meta_arr(&self, key: &str) -> io::Result<Vec<u64>> {
        self.meta
            .get(key)
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).collect())
            .ok_or_else(|| bad(format!("missing metadata {key}")))
    }
}

/// `(shard, start, end)` ranges in file order, those that touch joined.
#[cfg(target_os = "macos")]
fn merged(mut ranges: Vec<(usize, usize, usize)>) -> Vec<(usize, usize, usize)> {
    ranges.sort_unstable();
    ranges.dedup_by(|b, a| {
        let touch = a.0 == b.0 && b.1 <= a.2;
        if touch {
            a.2 = a.2.max(b.2);
        }
        touch
    });
    ranges
}

fn map(path: &Path) -> io::Result<Mmap> {
    // Safety: weight files are treated as read-only for the process lifetime.
    let m = unsafe { Mmap::map(&std::fs::File::open(path)?) }?;
    // Expert data sits between trunk tensors; skip MADV_RANDOM on Linux where
    // VM_RAND_READ disables reclaim recency (trunk is prefetched instead).
    #[cfg(all(unix, not(target_os = "linux")))]
    m.advise(memmap2::Advice::Random)?;
    Ok(m)
}

/// Fill `buf` from `offset` of `file`, which is open for ordinary reads.
#[cfg(windows)]
fn read_at(file: &std::fs::File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset)? {
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            n => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn read_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn touching_ranges_are_read_as_one() {
        let ranges = vec![(1, 0, 4), (0, 8, 12), (0, 0, 4), (0, 4, 6), (0, 5, 8)];
        assert_eq!(merged(ranges), [(0, 0, 12), (1, 0, 4)]);
    }

    #[test]
    fn released_and_copied_weights_read_the_same() {
        // Three F32 tensors, the small ones sharing pages with each other and
        // with the large one between them.
        let lens = [100usize, 40_000, 7];
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend((lens.len() as u64).to_le_bytes());
        file.extend(0u64.to_le_bytes());
        let mut offset = 0u64;
        for (i, &n) in lens.iter().enumerate() {
            let name = format!("t{i}");
            file.extend((name.len() as u64).to_le_bytes());
            file.extend(name.bytes());
            file.extend(1u32.to_le_bytes());
            file.extend((n as u64).to_le_bytes());
            file.extend(0u32.to_le_bytes());
            file.extend(offset.to_le_bytes());
            offset += (4 * n as u64).next_multiple_of(32);
        }
        file.resize(file.len().next_multiple_of(32), 0);
        let data = file.len();
        file.extend((0..offset).map(|i| (i % 251) as u8));
        let path = std::env::temp_dir().join(format!("ts-release-{}.gguf", std::process::id()));
        std::fs::write(&path, &file).unwrap();

        let mut g = Gguf::open(&path).unwrap();
        let want: Vec<Vec<u8>> = (0..lens.len())
            .map(|i| {
                let t = g.get(&format!("t{i}")).unwrap();
                assert!(t.offset as usize >= data);
                file[t.offset as usize..(t.offset + t.nbytes) as usize].to_vec()
            })
            .collect();
        let check = |g: &Gguf| {
            for (i, want) in want.iter().enumerate() {
                assert_eq!(g.bytes(&format!("t{i}")).unwrap(), want, "t{i}");
            }
        };
        check(&g);
        // One tensor, part of one, past its end, and nothing.
        g.release("t1", 0..usize::MAX);
        g.release("t0", 3..50);
        g.release("t2", 1000..2000);
        g.release("missing", 0..4);
        check(&g);
        assert_eq!(
            g.copy_trunk().unwrap(),
            4 * lens.iter().sum::<usize>() as u64
        );
        for i in 0..lens.len() {
            g.release(&format!("t{i}"), 0..usize::MAX);
        }
        check(&g);
        drop(g);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn unmapped_files_keep_copied_weights_and_rows() {
        // An embedding table apart from the output head, as the F32 [3, 4]
        // tensors `token_embd`, `output` and `norm`.
        let names = ["token_embd.weight", "output.weight", "norm.weight"];
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend((names.len() as u64).to_le_bytes());
        file.extend(0u64.to_le_bytes());
        for (i, name) in names.iter().enumerate() {
            file.extend((name.len() as u64).to_le_bytes());
            file.extend(name.bytes());
            file.extend(2u32.to_le_bytes());
            file.extend(3u64.to_le_bytes());
            file.extend(4u64.to_le_bytes());
            file.extend(0u32.to_le_bytes());
            file.extend((64 * i as u64).to_le_bytes());
        }
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend((0..48).flat_map(|i| (i as f32).to_le_bytes()));
        let path = std::env::temp_dir().join(format!("ts-unmap-{}.gguf", std::process::id()));
        std::fs::write(&path, &file).unwrap();

        let mut g = Gguf::open(&path).unwrap();
        let rows = |g: &Gguf| -> Vec<Vec<f32>> {
            names
                .iter()
                .skip(1)
                .flat_map(|n| (0..4).map(|r| g.row(n, r).unwrap()))
                .collect()
        };
        // Nothing copied yet: the maps must stay.
        assert!(!g.unmap(|_| false).unwrap());
        let want = rows(&g);
        let embedding: Vec<_> = (0..4).map(|r| g.row(names[0], r).unwrap()).collect();
        assert_eq!(embedding[1], [3.0, 4.0, 5.0]);
        g.copy_trunk().unwrap();
        assert_eq!(g.unmap(|_| false).unwrap(), cfg!(windows));
        assert_eq!(rows(&g), want);
        for (r, want) in embedding.iter().enumerate() {
            assert_eq!(&g.row(names[0], r).unwrap(), want);
        }
        assert_eq!(g.bytes(names[0]).is_err(), cfg!(windows));
        g.release(names[0], 0..usize::MAX);
        if cfg!(windows) {
            assert!(g.row(names[0], 4).is_err());
        }
        drop(g);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn model_paths_resolve_files_folders_and_split_sets() {
        assert_eq!(split_base("Q-00002-of-00003.gguf"), "Q");
        assert_eq!(split_base("gpt-oss-20b-MXFP4.gguf"), "gpt-oss-20b-MXFP4");
        // Multi-byte characters where the split suffix would be: no panic.
        assert_eq!(split_base("modèle-éé-ééé.gguf"), "modèle-éé-ééé");
        assert_eq!(split_base("x-ééééééé.gguf"), "x-ééééééé");
        assert_eq!(split_base("é-00001-of-00002.gguf"), "é");
        let d = std::env::temp_dir().join(format!("ts-resolve-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for f in [
            "A-00001-of-00002.gguf",
            "A-00002-of-00002.gguf",
            "._A-00001-of-00002.gguf",
            "eagle3-A.gguf",
            "mtp-A.gguf",
            "B.gguf",
        ] {
            std::fs::write(d.join(f), b"").unwrap();
        }
        let names = |v: Vec<PathBuf>| -> Vec<String> {
            v.iter()
                .map(|p| p.file_name().unwrap().to_string_lossy().into())
                .collect()
        };
        // A split part brings its siblings; a single file stands alone.
        assert_eq!(
            names(resolve(&d.join("A-00001-of-00002.gguf")).unwrap()),
            ["A-00001-of-00002.gguf", "A-00002-of-00002.gguf"]
        );
        assert_eq!(names(resolve(&d.join("B.gguf")).unwrap()), ["B.gguf"]);
        // A folder with two models is ambiguous; one model (plus companions) is fine.
        assert!(resolve(&d).is_err());
        std::fs::remove_file(d.join("B.gguf")).unwrap();
        assert_eq!(names(resolve(&d).unwrap()).len(), 2);
        let shards = resolve(&d).unwrap();
        for (arch, want) in [("qwen4exp", "mtp-A.gguf"), ("gpt-oss", "eagle3-A.gguf")] {
            assert!(is_companion(want));
            let found = find_mtp(&shards, arch).unwrap();
            assert_eq!(found.file_name().unwrap(), want);
        }
        std::fs::remove_file(d.join("eagle3-A.gguf")).unwrap();
        let e = find_mtp(&shards, "gpt-oss").unwrap_err().to_string();
        assert!(e.contains("eagle3-*.gguf"), "{e}");
        std::fs::remove_dir_all(d).ok();
    }

    #[test]
    fn short_names_resolve_models_dir_then_hf_cache_then_error() {
        let _env_lock = crate::registry::ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = std::env::temp_dir().join(format!("ts-short-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let models = root.join("models");
        let cache = root.join("hf-cache");
        let local = root.join("local").join("gpt");
        let model_dir = models.join("gpt");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&local).unwrap();
        let model_file = model_dir.join("gpt-oss-20b-MXFP4.gguf");
        std::fs::write(&model_file, b"").unwrap();
        let local_file = local.join("local-model.gguf");
        std::fs::write(&local_file, b"").unwrap();

        let prev_models = std::env::var_os("THETASPOOL_MODELS");
        let prev_cache = std::env::var_os("HF_HUB_CACHE");
        let prev_home = std::env::var_os("HOME");
        let prev_profile = std::env::var_os("USERPROFILE");
        // Safety: only this test mutates these env vars.
        unsafe {
            std::env::set_var("THETASPOOL_MODELS", &models);
            std::env::set_var("HF_HUB_CACHE", &cache);
            std::env::set_var("HOME", &root);
            std::env::set_var("USERPROFILE", &root);
        }

        // Short name resolves from the models folder.
        assert_eq!(resolve(Path::new("gpt")).unwrap(), vec![model_file]);

        // Case does not matter, and the folder keeps the config's spelling.
        let typed = resolve(Path::new("GPT")).unwrap();
        assert!(typed[0].ends_with("gpt/gpt-oss-20b-MXFP4.gguf"));

        // A folder named like the short name given as a path wins.
        assert_eq!(resolve(&local).unwrap(), vec![local_file]);

        // With the models folder empty, it resolves from the hub cache.
        std::fs::remove_dir_all(&model_dir).unwrap();
        let repo_dir = cache.join("models--ggml-org--gpt-oss-20b-GGUF");
        let snap_dir = repo_dir.join("snapshots").join("abc");
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::create_dir_all(&snap_dir).unwrap();
        std::fs::write(repo_dir.join("refs").join("main"), "abc\n").unwrap();
        let snap_file = snap_dir.join("gpt-oss-20b-MXFP4.gguf");
        std::fs::write(&snap_file, b"").unwrap();
        assert_eq!(resolve(Path::new("gpt")).unwrap(), vec![snap_file]);

        // Unknown in both gives an error pointing at `thetaspool pull`.
        std::fs::remove_dir_all(&repo_dir).unwrap();
        let err = resolve(Path::new("gpt")).unwrap_err().to_string();
        assert!(
            err.contains("thetaspool pull gpt"),
            "unexpected error: {err}"
        );

        // Safety: restore env vars.
        unsafe {
            match prev_models {
                Some(v) => std::env::set_var("THETASPOOL_MODELS", v),
                None => std::env::remove_var("THETASPOOL_MODELS"),
            }
            match prev_cache {
                Some(v) => std::env::set_var("HF_HUB_CACHE", v),
                None => std::env::remove_var("HF_HUB_CACHE"),
            }
            match prev_home {
                Some(v) => std::env::set_var("HOME", v),
                None => std::env::remove_var("HOME"),
            }
            match prev_profile {
                Some(v) => std::env::set_var("USERPROFILE", v),
                None => std::env::remove_var("USERPROFILE"),
            }
        }
        let _ = std::fs::remove_dir_all(root);
    }
}
