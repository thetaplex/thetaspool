//! GGUF (v2/v3) header reader: metadata and tensor table.
//!
//! Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

use crate::quant::{QMatrix, dequant_block};
use memmap2::Mmap;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{self, BufReader, Read};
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

pub struct Gguf {
    pub shards: Vec<PathBuf>,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, GgufTensor>,
    maps: Vec<Mmap>,
    trunk_copy: Option<Mmap>,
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

/// Companion files in a model repo (MTP block, vision projector) are not models.
pub(crate) fn is_companion(name: &str) -> bool {
    name.starts_with("mtp-") || name.starts_with("mmproj-")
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

/// The files of one model, from any of:
/// - a `.gguf` file (a split part brings its sibling parts),
/// - a folder holding one model (one file or one split set),
/// - a short name from the model registry (in `~/.thetaspool/models/<name>` or the hub cache),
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
    } else if let Some(e) = spec.to_str().and_then(crate::registry::find) {
        if let Some(dir) = crate::registry::models_dir()
            .map(|d| d.join(e.name))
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
            return Err(bad(format!("{s}: no such file or folder")));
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

/// The MTP companion file next to a model's files (`mtp-*.gguf`), if any.
pub fn find_mtp(shards: &[PathBuf]) -> Option<PathBuf> {
    let dir = shards.first()?.parent()?;
    gguf_files(dir).ok()?.into_iter().find(|p| {
        p.file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("mtp-"))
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
        !name.contains("_exps.")
            && !name.ends_with("per_layer_token_embd.weight")
            && (name != "token_embd.weight" || !self.tensors.contains_key("output.weight"))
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

    /// Lock the trunk tensors in RAM and return the bytes locked. Under memory
    /// pressure the page cache evicts trunk pages and reads them again for
    /// every token; locked pages stay. May need a higher `RLIMIT_MEMLOCK`
    /// (`ulimit -l`). On failure nothing stays locked.
    #[cfg(unix)]
    pub fn lock_trunk(&self) -> io::Result<u64> {
        let mut done: Vec<(*const u8, usize)> = Vec::new();
        for (shard, start, end) in self.trunk_ranges(None) {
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
    /// unsupported; needs no permission.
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
            buf[*off..*off + *len].copy_from_slice(src);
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
        // Safety: weight files are treated as read-only for the process lifetime.
        let maps = shards
            .iter()
            .map(|p| {
                let m = unsafe { Mmap::map(&std::fs::File::open(p)?) }?;
                // Expert data sits between trunk tensors; skip MADV_RANDOM on Linux
                // where VM_RAND_READ disables reclaim recency (trunk is prefetched instead).
                #[cfg(all(unix, not(target_os = "linux")))]
                m.advise(memmap2::Advice::Random)?;
                Ok(m)
            })
            .collect::<io::Result<_>>()?;
        Ok(Self {
            shards,
            meta,
            tensors,
            maps,
            trunk_copy: None,
        })
    }

    /// Add the tensors of another file that this model lacks (the separate MTP
    /// block file). Returns that file's metadata.
    pub fn add(&mut self, path: &Path) -> io::Result<HashMap<String, Value>> {
        let shard = self.shards.len();
        let (meta, tensors) = read_header(path, shard)?;
        // Safety: as in `open_header`.
        let m = unsafe { Mmap::map(&std::fs::File::open(path)?) }?;
        #[cfg(all(unix, not(target_os = "linux")))]
        m.advise(memmap2::Advice::Random)?;
        for (name, t) in tensors {
            if t.offset + t.nbytes > m.len() as u64 {
                return Err(bad(format!(
                    "{name} runs past the end of {}",
                    path.display()
                )));
            }
            self.tensors.entry(name).or_insert(t);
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
        if let (Some(o), Some(copy)) = (t.copied, &self.trunk_copy) {
            return Ok(&copy[o..o + t.nbytes as usize]);
        }
        Ok(&self.maps[t.shard][t.offset as usize..(t.offset + t.nbytes) as usize])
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(
            find_mtp(&resolve(&d).unwrap())
                .unwrap()
                .file_name()
                .unwrap(),
            "mtp-A.gguf"
        );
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
        let local = root.join("local").join("gpt-oss-20b");
        let model_dir = models.join("gpt-oss-20b");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&local).unwrap();
        let model_file = model_dir.join("gpt-oss-20b-MXFP4.gguf");
        std::fs::write(&model_file, b"").unwrap();
        let local_file = local.join("local-model.gguf");
        std::fs::write(&local_file, b"").unwrap();

        let prev_models = std::env::var_os("THETASPOOL_MODELS");
        let prev_cache = std::env::var_os("HF_HUB_CACHE");
        // Safety: only this test mutates these env vars.
        unsafe {
            std::env::set_var("THETASPOOL_MODELS", &models);
            std::env::set_var("HF_HUB_CACHE", &cache);
        }

        // Short name resolves from the models folder.
        assert_eq!(resolve(Path::new("gpt-oss-20b")).unwrap(), vec![model_file]);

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
        assert_eq!(resolve(Path::new("gpt-oss-20b")).unwrap(), vec![snap_file]);

        // Unknown in both gives an error pointing at `thetaspool pull`.
        std::fs::remove_dir_all(&repo_dir).unwrap();
        let err = resolve(Path::new("gpt-oss-20b")).unwrap_err().to_string();
        assert!(
            err.contains("thetaspool pull gpt-oss-20b"),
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
        }
        let _ = std::fs::remove_dir_all(root);
    }
}
