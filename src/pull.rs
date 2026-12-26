//! Download tested models from Hugging Face through `curl`.

use crate::gguf;
use crate::registry::{self, Entry};
use serde_json::Value;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteFile {
    pub name: String,
    pub size: u64,
    pub sha256: Option<String>,
}

fn err(msg: impl Into<String>) -> io::Error {
    io::Error::other(msg.into())
}

fn local_name(f: &RemoteFile) -> &str {
    f.name.rsplit('/').next().unwrap_or(&f.name)
}

fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

fn curl_available() -> bool {
    Command::new("curl")
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn hf_endpoint() -> String {
    match std::env::var("HF_ENDPOINT") {
        Ok(s) if !s.trim().is_empty() => s.trim().trim_end_matches('/').to_string(),
        _ => "https://huggingface.co".to_string(),
    }
}

fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN").ok().filter(|s| !s.is_empty())
}

fn fetch_meta(url: &str, token: Option<&str>) -> io::Result<String> {
    let mut cmd = Command::new("curl");
    cmd.arg("-sSL");
    if let Some(tok) = token {
        cmd.arg("-H").arg(format!("Authorization: Bearer {tok}"));
    }
    cmd.args(["-w", "\n%{http_code}", url]).stdin(Stdio::null());
    let out = cmd
        .output()
        .map_err(|_| err("pull needs `curl` on the PATH"))?;
    if !out.status.success() {
        let detail = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let code = out
            .status
            .code()
            .map_or_else(|| "signal".to_string(), |c| c.to_string());
        return Err(err(if detail.is_empty() {
            format!("metadata request failed: {url} (curl exit {code})")
        } else {
            format!("metadata request failed: {url}: {detail}")
        }));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let trimmed = stdout.trim_end_matches(['\r', '\n']);
    let (body, status) = trimmed
        .rsplit_once('\n')
        .ok_or_else(|| err(format!("unexpected curl output from {url}")))?;
    let status = status.trim();
    if status != "200" {
        return Err(err(format!("HTTP {status} from {url}")));
    }
    Ok(body.to_string())
}

/// Parse a Hugging Face `/api/models/<repo>/revision/main?blobs=true` response.
pub fn parse_meta(json: &str) -> io::Result<(String, Vec<RemoteFile>)> {
    let v: Value =
        serde_json::from_str(json).map_err(|e| err(format!("invalid metadata JSON: {e}")))?;
    let rev = v
        .get("sha")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| err("metadata missing \"sha\""))?
        .to_string();
    let siblings = v
        .get("siblings")
        .and_then(Value::as_array)
        .ok_or_else(|| err("metadata missing \"siblings\""))?;
    let mut files = Vec::with_capacity(siblings.len());
    for item in siblings {
        let Some(name) = item.get("rfilename").and_then(Value::as_str) else {
            continue;
        };
        let lfs = item.get("lfs");
        let size = lfs
            .and_then(|l| l.get("size"))
            .and_then(Value::as_u64)
            .or_else(|| item.get("size").and_then(Value::as_u64))
            .unwrap_or(0);
        let sha256 = lfs
            .and_then(|l| l.get("sha256"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        files.push(RemoteFile {
            name: name.to_string(),
            size,
            sha256,
        });
    }
    Ok((rev, files))
}

/// Select the model `.gguf` files matching `e.quant` (excluding companions) and `e.mtp`, if any.
pub fn select(e: &Entry, files: &[RemoteFile]) -> Vec<RemoteFile> {
    let quant = e.quant.to_lowercase();
    files
        .iter()
        .filter(|f| {
            let base = local_name(f);
            if e.mtp.as_deref().is_some_and(|m| f.name == m || base == m) {
                return true;
            }
            f.name.ends_with(".gguf")
                && !gguf::is_companion(base)
                && base.to_lowercase().contains(&quant)
        })
        .cloned()
        .collect()
}

/// Free bytes available to the caller on the filesystem holding `dir`.
#[cfg(unix)]
pub fn free_bytes(dir: &Path) -> io::Result<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let cpath = CString::new(dir.as_os_str().as_bytes())
        .map_err(|_| err(format!("path contains interior NUL: {}", dir.display())))?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(cpath.as_ptr(), &mut st) } != 0 {
        return Err(io::Error::last_os_error());
    }
    #[allow(clippy::unnecessary_cast)]
    let unit = if st.f_frsize != 0 {
        st.f_frsize as u64
    } else {
        st.f_bsize as u64
    };
    #[allow(clippy::unnecessary_cast)]
    Ok((st.f_bavail as u64).saturating_mul(unit))
}

/// Free bytes available to the caller on the filesystem holding `dir`.
#[cfg(windows)]
pub fn free_bytes(dir: &Path) -> io::Result<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let wide: Vec<u16> = dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut avail = 0u64;
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut avail,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(avail)
}

#[cfg(not(any(unix, windows)))]
pub fn free_bytes(_dir: &Path) -> io::Result<u64> {
    Ok(u64::MAX)
}

pub fn check_space(need: u64, free: u64) -> io::Result<()> {
    if free < need {
        return Err(err(format!(
            "not enough disk space: need {:.1} GB, {:.1} GB free",
            need as f64 / 1e9,
            free as f64 / 1e9
        )));
    }
    Ok(())
}

/// The entry to download: without its draft model file unless `mtp` asks for it.
fn wanted(entry: &Entry, mtp: bool) -> io::Result<Entry> {
    if mtp && entry.mtp.is_none() {
        return Err(err(format!(
            "{0}: no draft model file; add `mtp:` to {0} in the config file",
            entry.name
        )));
    }
    let mut e = entry.clone();
    e.mtp = e.mtp.filter(|_| mtp);
    Ok(e)
}

/// Pull a tested model by short name into `~/.thetaspool/models/<name>` (`$THETASPOOL_MODELS`).
/// `mtp` adds its draft model file.
pub fn pull(name: &str, mtp: bool) -> io::Result<()> {
    let models = registry::load_or_create()?;
    let entry = registry::find(&models, name).ok_or_else(|| {
        let known = models
            .iter()
            .map(|e| e.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let file = registry::config_path().map_or(String::new(), |p| p.display().to_string());
        err(format!("unknown model {name}; known: {known} (see {file})"))
    })?;
    let entry = &wanted(entry, mtp)?;
    // From here on, the name as the config writes it, not as typed.
    let name = entry.name.as_str();
    if !curl_available() {
        return Err(err("pull needs `curl` on the PATH"));
    }

    let endpoint = hf_endpoint();
    let token = hf_token();
    let meta_url = format!(
        "{endpoint}/api/models/{}/revision/main?blobs=true",
        entry.repo
    );
    let json = fetch_meta(&meta_url, token.as_deref())?;
    let (rev, files) = parse_meta(&json)?;
    let selected = select(entry, &files);
    if selected.is_empty() {
        return Err(err(format!(
            "no files in {} match {} ({})",
            entry.repo, entry.name, entry.quant
        )));
    }
    if let Some(m) = &entry.mtp
        && !selected.iter().any(|f| f.name == *m || local_name(f) == m)
    {
        return Err(err(format!("no file {m} in {}", entry.repo)));
    }

    if let Some((owner, repo_name)) = entry.repo.split_once('/')
        && let Ok(Some(snap)) = gguf::hf_snapshot(owner, repo_name)
        && selected.iter().all(|f| {
            let p = snap.join(&f.name);
            std::fs::metadata(&p).is_ok_and(|m| m.is_file() && m.len() == f.size)
        })
    {
        println!("{name}: present in {}", snap.display());
        return Ok(());
    }

    let dir = registry::models_dir()
        .ok_or_else(|| err("cannot determine models folder (set THETASPOOL_MODELS or HOME)"))?
        .join(name);
    std::fs::create_dir_all(&dir)?;

    let mut missing = Vec::new();
    let mut remaining = 0u64;
    for f in &selected {
        let dest = dir.join(local_name(f));
        if std::fs::metadata(&dest).is_ok_and(|m| m.is_file() && m.len() == f.size) {
            continue;
        }
        let part = part_path(&dest);
        let have = std::fs::metadata(&part).map_or(0, |m| if m.is_file() { m.len() } else { 0 });
        if have > f.size {
            let _ = std::fs::remove_file(&part);
            remaining = remaining.saturating_add(f.size);
        } else {
            remaining = remaining.saturating_add(f.size - have);
        }
        missing.push(f);
    }
    if missing.is_empty() {
        println!("{name}: present in {}", dir.display());
        return Ok(());
    }

    if remaining > 0 {
        check_space(remaining, free_bytes(&dir)?)?;
    }

    for f in missing {
        let local = local_name(f);
        let dest = dir.join(local);
        let part = part_path(&dest);
        let url = format!("{endpoint}/{}/resolve/{rev}/{}", entry.repo, f.name);
        let already_full = std::fs::metadata(&part).is_ok_and(|m| m.is_file() && m.len() == f.size);
        if !already_full {
            let mut cmd = Command::new("curl");
            cmd.args(["-fL", "-C", "-", "--progress-bar"]);
            if let Some(tok) = token.as_deref() {
                cmd.arg("-H").arg(format!("Authorization: Bearer {tok}"));
            }
            cmd.arg("-o").arg(&part).arg(&url).stdin(Stdio::null());
            let status = cmd
                .status()
                .map_err(|_| err("pull needs `curl` on the PATH"))?;
            if !status.success() {
                let code = status
                    .code()
                    .map_or_else(|| "signal".to_string(), |c| c.to_string());
                return Err(err(format!("download failed: {url} (curl exit {code})")));
            }
        }
        let size_ok = std::fs::metadata(&part).is_ok_and(|m| m.is_file() && m.len() == f.size);
        let hash_ok = match &f.sha256 {
            Some(expected) if size_ok => sha256_file(&part)? == *expected,
            Some(_) => false,
            None => true,
        };
        if !size_ok || !hash_ok {
            let _ = std::fs::remove_file(&part);
            return Err(err(format!(
                "{local}: checksum mismatch; deleted, run pull again"
            )));
        }
        std::fs::rename(&part, &dest)?;
    }

    println!("{name}: downloaded to {}", dir.display());
    Ok(())
}

// ponytail: portable scalar SHA-256 (FIPS 180-4); a hardware-accelerated implementation is the upgrade if hashing time matters.
struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

const SHA256_INIT: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    fn new() -> Self {
        Self {
            h: SHA256_INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, chunk) in w[..16].iter_mut().zip(block.chunks_exact(4)) {
            *slot = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for (&k, &wt) in SHA256_K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(wt);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        let chunks = data.chunks_exact(64);
        let rem = chunks.remainder();
        for chunk in chunks {
            let block: &[u8; 64] = chunk.try_into().unwrap();
            self.compress(block);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn finish(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (dst, word) in out.chunks_exact_mut(4).zip(self.h.iter()) {
            dst.copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

fn sha256_hex(digest: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// SHA-256 of a file as lowercase hex, streaming over a 1 MiB buffer.
pub fn sha256_file(p: &Path) -> io::Result<String> {
    let mut f = std::fs::File::open(p)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(sha256_hex(hasher.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    fn sha256_bytes(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        sha256_hex(h.finish())
    }

    #[test]
    fn sha256_matches_fips_test_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut split = Sha256::new();
        split.update(b"a");
        split.update(b"bc");
        assert_eq!(
            sha256_hex(split.finish()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let path = std::env::temp_dir().join(format!("ts-sha256-{}.bin", std::process::id()));
        std::fs::write(&path, vec![b'a'; 1_000_000]).unwrap();
        let got = sha256_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            got,
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn parse_meta_and_select_match_registry_repo_shapes() {
        let qwen4_json = r#"{
            "sha": "1111aaaa",
            "siblings": [
                {"rfilename": "README.md", "size": 420},
                {
                    "rfilename": "Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf",
                    "size": 135,
                    "lfs": {"size": 20000000000, "sha256": "aaaa1111"}
                },
                {
                    "rfilename": "Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf",
                    "lfs": {"size": 12900000000, "sha256": "bbbb2222"}
                },
                {
                    "rfilename": "Qwen4-35B-A3B-Q8_0.gguf",
                    "lfs": {"size": 40000000000, "sha256": "cccc3333"}
                },
                {
                    "rfilename": "mmproj-Qwen4-Q4_K_M.gguf",
                    "lfs": {"size": 500000000, "sha256": "dddd4444"}
                },
                {
                    "rfilename": "mtp-Qwen4-35B-A3B-Q8_0.gguf",
                    "lfs": {"size": 2000000000, "sha256": "eeee5555"}
                }
            ]
        }"#;
        let (rev, files) = parse_meta(qwen4_json).unwrap();
        assert_eq!(rev, "1111aaaa");
        assert_eq!(files[0].size, 420);
        assert_eq!(files[0].sha256, None);
        let picked = select(
            registry::find(&registry::defaults(), "qwen4").unwrap(),
            &files,
        );
        let names: Vec<&str> = picked.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf",
                "Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf",
                "mtp-Qwen4-35B-A3B-Q8_0.gguf",
            ]
        );
        assert_eq!(picked[0].size, 20_000_000_000);
        assert_eq!(picked[0].sha256.as_deref(), Some("aaaa1111"));

        let qwen38_json = r#"{
            "sha": "2222bbbb",
            "siblings": [
                {
                    "rfilename": "Qwen3.8-Flash-Next-Q4_K_M-00001-of-00002.gguf",
                    "lfs": {"size": 60000000000, "sha256": "1111"}
                },
                {
                    "rfilename": "Qwen3.8-Flash-Next-Q4_K_M-00002-of-00002.gguf",
                    "lfs": {"size": 59600000000, "sha256": "2222"}
                },
                {
                    "rfilename": "Qwen3.8-Flash-Next-Q8_0.gguf",
                    "lfs": {"size": 190000000000, "sha256": "3333"}
                }
            ]
        }"#;
        let (rev, files) = parse_meta(qwen38_json).unwrap();
        assert_eq!(rev, "2222bbbb");
        let picked = select(
            registry::find(&registry::defaults(), "flash").unwrap(),
            &files,
        );
        let names: Vec<&str> = picked.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "Qwen3.8-Flash-Next-Q4_K_M-00001-of-00002.gguf",
                "Qwen3.8-Flash-Next-Q4_K_M-00002-of-00002.gguf",
            ]
        );

        let gpt_json = r#"{
            "sha": "3333cccc",
            "siblings": [
                {
                    "rfilename": "gpt-oss-20b-MXFP4.gguf",
                    "lfs": {"size": 12100000000, "sha256": "9999"}
                },
                {
                    "rfilename": "gpt-oss-20b-F16.gguf",
                    "lfs": {"size": 41000000000, "sha256": "8888"}
                }
            ]
        }"#;
        let (rev, files) = parse_meta(gpt_json).unwrap();
        assert_eq!(rev, "3333cccc");
        let picked = select(
            registry::find(&registry::defaults(), "gpt").unwrap(),
            &files,
        );
        let names: Vec<&str> = picked.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["gpt-oss-20b-MXFP4.gguf"]);
    }

    #[test]
    fn check_space_reports_needed_and_free_gb() {
        assert!(check_space(12_100_000_000, 12_100_000_000).is_ok());
        assert!(check_space(12_100_000_000, 20_000_000_000).is_ok());
        let msg = check_space(34_900_000_000, 10_200_000_000)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("34.9 GB"), "unexpected message: {msg}");
        assert!(msg.contains("10.2 GB"), "unexpected message: {msg}");
        assert!(
            msg.contains("not enough disk space"),
            "unexpected message: {msg}"
        );
    }

    #[test]
    fn unknown_model_error_lists_known_names() {
        let _env_lock = registry::ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // `pull` writes the config file, so give it a home of its own.
        let home = std::env::temp_dir().join(format!("ts-pull-unknown-{}", std::process::id()));
        let saved = ["HOME", "USERPROFILE"].map(|k| (k, std::env::var_os(k)));
        // Safety: guarded by ENV_LOCK.
        unsafe { saved.iter().for_each(|(k, _)| std::env::set_var(k, &home)) };
        let msg = pull("llama-9", false).unwrap_err().to_string();
        // Safety: restore the variables saved above.
        unsafe {
            for (k, v) in saved {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
        let _ = std::fs::remove_dir_all(home);
        assert!(msg.contains("config.yaml"), "unexpected message: {msg}");
        assert!(msg.contains("llama-9"), "unexpected message: {msg}");
        for e in &registry::defaults() {
            assert!(msg.contains(&e.name), "missing {} in: {msg}", e.name);
        }
    }

    #[test]
    fn end_to_end_pull_resume_cache_and_checksum() {
        if !curl_available() {
            return;
        }
        let _env_lock = registry::ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        struct EnvGuard {
            saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
        }
        impl EnvGuard {
            fn new(keys: &[&'static str]) -> Self {
                let saved = keys.iter().map(|&k| (k, std::env::var_os(k))).collect();
                Self { saved }
            }
            fn set(&self, k: &str, v: impl AsRef<std::ffi::OsStr>) {
                // Safety: only this test mutates these env vars.
                unsafe { std::env::set_var(k, v) };
            }
        }
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                // Safety: restore env vars saved before the test.
                unsafe {
                    for (k, v) in &self.saved {
                        match v {
                            Some(val) => std::env::set_var(k, val),
                            None => std::env::remove_var(k),
                        }
                    }
                }
            }
        }

        struct ServerGuard {
            addr: std::net::SocketAddr,
            stop: Arc<AtomicBool>,
            handle: Option<std::thread::JoinHandle<()>>,
            root: PathBuf,
        }
        impl Drop for ServerGuard {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::SeqCst);
                let _ = TcpStream::connect(self.addr);
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
                let _ = std::fs::remove_dir_all(&self.root);
            }
        }

        let payload: Vec<u8> = (0..300 * 1024usize)
            .map(|i| ((i * 31 + 17) & 0xff) as u8)
            .collect();
        let expected_sha = sha256_bytes(&payload);
        let rev = "deadbeef1234";
        let meta_json = format!(
            r#"{{"sha":"{rev}","siblings":[{{"rfilename":"gpt-oss-20b-MXFP4.gguf","lfs":{{"size":{},"sha256":"{expected_sha}"}}}}]}}"#,
            payload.len()
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let corrupt = Arc::new(AtomicBool::new(false));
        let fail_meta = Arc::new(AtomicBool::new(false));
        let saw_range = Arc::new(AtomicBool::new(false));
        let file_reqs = Arc::new(AtomicUsize::new(0));

        let srv_stop = Arc::clone(&stop);
        let srv_corrupt = Arc::clone(&corrupt);
        let srv_fail_meta = Arc::clone(&fail_meta);
        let srv_saw_range = Arc::clone(&saw_range);
        let srv_file_reqs = Arc::clone(&file_reqs);
        let srv_payload = payload.clone();

        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if srv_stop.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                let mut req_buf = Vec::new();
                let mut tmp = [0u8; 1024];
                loop {
                    match stream.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            req_buf.extend_from_slice(&tmp[..n]);
                            if req_buf.windows(4).any(|w| w == b"\r\n\r\n") || req_buf.len() > 65536
                            {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let req = String::from_utf8_lossy(&req_buf);
                let mut lines = req.split("\r\n");
                let target = lines
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("");
                let mut range_start: Option<u64> = None;
                for line in lines {
                    if line.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("range")
                        && let Some(rest) = v.trim().strip_prefix("bytes=")
                        && let Some((start_s, _)) = rest.split_once('-')
                        && let Ok(n) = start_s.parse::<u64>()
                    {
                        range_start = Some(n);
                    }
                }

                if target.starts_with("/api/models/ggml-org/gpt-oss-20b-GGUF/revision/main") {
                    if srv_fail_meta.load(Ordering::SeqCst) {
                        let _ = stream.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    } else {
                        let body = meta_json.as_bytes();
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(body);
                    }
                } else if target
                    == format!("/ggml-org/gpt-oss-20b-GGUF/resolve/{rev}/gpt-oss-20b-MXFP4.gguf")
                {
                    srv_file_reqs.fetch_add(1, Ordering::SeqCst);
                    let mut body = srv_payload.clone();
                    if srv_corrupt.load(Ordering::SeqCst) {
                        body[0] ^= 0xff;
                    }
                    if let Some(start) = range_start {
                        srv_saw_range.store(true, Ordering::SeqCst);
                        let start = start as usize;
                        if start < body.len() {
                            let slice = &body[start..];
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len() - 1,
                                body.len(),
                                slice.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(slice);
                        } else {
                            let hdr = format!(
                                "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                        }
                    } else {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&body);
                    }
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
                let _ = stream.flush();
            }
        });

        let root = std::env::temp_dir().join(format!("ts-pull-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let models_a = root.join("models-a");
        let models_d = root.join("models-d");
        let models_e = root.join("models-e");
        let hf_cache = root.join("hf-cache");
        std::fs::create_dir_all(&models_a).unwrap();
        std::fs::create_dir_all(&models_d).unwrap();
        std::fs::create_dir_all(&models_e).unwrap();
        std::fs::create_dir_all(&hf_cache).unwrap();

        let env = EnvGuard::new(&[
            "HF_ENDPOINT",
            "THETASPOOL_MODELS",
            "HF_HUB_CACHE",
            "HOME",
            "USERPROFILE",
        ]);
        let _server = ServerGuard {
            addr,
            stop,
            handle: Some(handle),
            root,
        };
        let endpoint = format!("http://{addr}");
        env.set("HF_ENDPOINT", &endpoint);
        env.set("THETASPOOL_MODELS", &models_a);
        env.set("HF_HUB_CACHE", &hf_cache);
        let home = models_e.with_file_name("home");
        env.set("HOME", &home);
        env.set("USERPROFILE", &home);

        let final_a = models_a.join("gpt").join("gpt-oss-20b-MXFP4.gguf");
        let part_a = part_path(&final_a);

        // (a) Fresh pull downloads the file, into the folder the config names.
        pull("GPT", false).unwrap();
        let folders: Vec<_> = std::fs::read_dir(&models_a)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(folders, ["gpt"]);
        assert_eq!(std::fs::read(&final_a).unwrap(), payload);
        assert!(!part_a.exists());
        assert_eq!(file_reqs.load(Ordering::SeqCst), 1);

        // (b) Resume from a half-written .part sends a Range request and completes.
        std::fs::remove_file(&final_a).unwrap();
        std::fs::write(&part_a, &payload[..payload.len() / 2]).unwrap();
        saw_range.store(false, Ordering::SeqCst);
        pull("gpt", false).unwrap();
        assert!(saw_range.load(Ordering::SeqCst), "expected Range request");
        assert_eq!(std::fs::read(&final_a).unwrap(), payload);
        assert!(!part_a.exists());
        assert_eq!(file_reqs.load(Ordering::SeqCst), 2);

        // (c) Second pull makes no file request (only metadata).
        pull("gpt", false).unwrap();
        assert_eq!(file_reqs.load(Ordering::SeqCst), 2);

        // (d) Corrupt bytes trigger checksum mismatch and delete .part without leaving final file.
        corrupt.store(true, Ordering::SeqCst);
        env.set("THETASPOOL_MODELS", &models_d);
        let msg = pull("gpt", false).unwrap_err().to_string();
        assert!(msg.contains("checksum mismatch"), "unexpected error: {msg}");
        let final_d = models_d.join("gpt").join("gpt-oss-20b-MXFP4.gguf");
        assert!(!final_d.exists());
        assert!(!part_path(&final_d).exists());

        // (e) Hub cache copy skips download.
        corrupt.store(false, Ordering::SeqCst);
        let repo_dir = hf_cache.join("models--ggml-org--gpt-oss-20b-GGUF");
        let snap_dir = repo_dir.join("snapshots").join(rev);
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::create_dir_all(&snap_dir).unwrap();
        std::fs::write(repo_dir.join("refs").join("main"), format!("{rev}\n")).unwrap();
        std::fs::write(snap_dir.join("gpt-oss-20b-MXFP4.gguf"), &payload).unwrap();
        env.set("THETASPOOL_MODELS", &models_e);
        let reqs_before = file_reqs.load(Ordering::SeqCst);
        pull("gpt", false).unwrap();
        assert_eq!(file_reqs.load(Ordering::SeqCst), reqs_before);
        assert!(!models_e.join("gpt").exists());

        // (f) Non-200 metadata response reports HTTP status and URL.
        fail_meta.store(true, Ordering::SeqCst);
        let msg = pull("gpt", false).unwrap_err().to_string();
        assert!(msg.contains("HTTP 404"), "unexpected error: {msg}");
        assert!(msg.contains(&endpoint), "missing URL in error: {msg}");
    }

    #[test]
    fn pull_gets_the_draft_file_only_with_mtp() {
        let models = registry::defaults();
        let mut e = registry::find(&models, "gpt").unwrap().clone();
        let file = |name: &str| RemoteFile {
            name: name.into(),
            size: 1,
            sha256: None,
        };
        let files = [
            file("gpt-oss-20b-MXFP4.gguf"),
            file("eagle3-gpt-oss-20b-Q8_0.gguf"),
        ];
        assert_eq!(select(&wanted(&e, false).unwrap(), &files), files[..1]);
        assert_eq!(select(&wanted(&e, true).unwrap(), &files), files);
        e.mtp = None;
        assert!(wanted(&e, false).is_ok());
        let msg = wanted(&e, true).unwrap_err().to_string();
        assert!(msg.contains("gpt") && msg.contains("`mtp:`"), "{msg}");
    }

    #[test]
    #[ignore]
    fn registry_metadata_online() {
        let endpoint = hf_endpoint();
        let token = hf_token();
        for entry in &registry::defaults() {
            let url = format!(
                "{endpoint}/api/models/{}/revision/main?blobs=true",
                entry.repo
            );
            let json = fetch_meta(&url, token.as_deref()).expect(&entry.name);
            let (_, files) = parse_meta(&json).expect(&entry.name);
            let selected = select(entry, &files);
            assert!(
                !selected.is_empty(),
                "{} ({}): no files matched {}",
                entry.name,
                entry.repo,
                entry.quant
            );
            for f in &selected {
                assert!(f.size > 0, "{}: {} has size 0", entry.name, f.name);
            }
            if let Some(mtp) = &entry.mtp {
                let is_mtp = |f: &RemoteFile| f.name == *mtp || local_name(f) == mtp;
                assert!(
                    selected.iter().any(is_mtp),
                    "{}: missing MTP file {mtp}",
                    entry.name
                );
            }
        }
    }
}
