//! Platform I/O layer: uncached positional reads and (on Unix) read-only file
//! mappings.
//!
//! Direct reads bypass the OS page cache, widened to `ALIGN` into an aligned
//! buffer. On Unix, `DirectFile::map` instead maps ranges from the page cache
//! so pages survive process restarts.

#[cfg(not(unix))]
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::fs::File;
use std::io;
use std::ops::Deref;
use std::path::Path;
#[cfg(unix)]
use std::sync::Arc;

/// Alignment for direct I/O: covers 512 B and 4 KiB sectors.
pub const ALIGN: usize = 4096;

/// Heap buffer aligned to `ALIGN`.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

/// Freed buffers kept for reuse, so steady-state expert loads skip the page
/// faults of fresh memory. Bounded: anything past `POOL_MAX` goes back to the OS.
static POOL: std::sync::Mutex<(Vec<AlignedBuf>, usize)> = std::sync::Mutex::new((Vec::new(), 0));
const POOL_MAX: usize = 256 << 20;

/// The pool, even after a panic elsewhere poisoned its lock: its state is
/// always consistent, and a panic in `Drop` during unwinding would abort.
fn pool() -> std::sync::MutexGuard<'static, (Vec<AlignedBuf>, usize)> {
    POOL.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl AlignedBuf {
    /// A buffer of at least `len` bytes. Contents are unspecified (reused
    /// buffers keep old bytes); reads overwrite what callers look at.
    pub fn new(len: usize) -> Self {
        let len = len.max(ALIGN).div_ceil(ALIGN) * ALIGN;
        {
            let mut pool = pool();
            if let Some(i) = pool.0.iter().position(|b| b.len == len) {
                pool.1 -= len;
                return pool.0.swap_remove(i);
            }
        }
        Self::fresh(len)
    }

    /// On Unix the pages come straight from `mmap` and go back on drop. Through
    /// malloc, freed expert buffers stayed in glibc's per-thread arenas: the
    /// process held about twice the expert budget.
    fn fresh(len: usize) -> Self {
        #[cfg(unix)]
        let ptr = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            );
            assert!(p != libc::MAP_FAILED, "mmap of {len} bytes failed");
            p as *mut u8
        };
        // Windows' heap hands large blocks to VirtualAlloc and returns them on free.
        #[cfg(not(unix))]
        let ptr = unsafe { alloc_zeroed(Layout::from_size_align(len, ALIGN).unwrap()) };
        assert!(!ptr.is_null(), "allocation of {len} bytes failed");
        Self { ptr, len }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.as_mut()
    }

    fn as_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn release(&mut self) {
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.ptr.cast(), self.len);
        }
        #[cfg(not(unix))]
        unsafe {
            dealloc(self.ptr, Layout::from_size_align(self.len, ALIGN).unwrap())
        }
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let mut pool = pool();
        if pool.1 + self.len <= POOL_MAX {
            pool.1 += self.len;
            // Move ownership into the pool; this husk then drops as a no-op.
            let b = AlignedBuf {
                ptr: self.ptr,
                len: self.len,
            };
            self.ptr = std::ptr::null_mut();
            pool.0.push(b);
        } else {
            drop(pool);
            self.release();
        }
    }
}

/// Read-only mapping of a whole file, shared by `DirectFile` and every `Region`
/// borrowing from it; unmapped once the last holder drops.
#[cfg(unix)]
struct FileMap {
    ptr: *mut u8,
    len: usize,
}

#[cfg(unix)]
unsafe impl Send for FileMap {}
#[cfg(unix)]
unsafe impl Sync for FileMap {}

#[cfg(unix)]
impl Drop for FileMap {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe {
                libc::munmap(self.ptr.cast(), self.len);
            }
        }
    }
}

enum Backing {
    Buf(AlignedBuf),
    #[cfg(unix)]
    Map {
        _owner: Arc<FileMap>,
        ptr: *const u8,
        len: usize,
    },
}

unsafe impl Send for Backing {}
unsafe impl Sync for Backing {}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Backing::Buf(b) => b,
            #[cfg(unix)]
            Backing::Map { ptr, len, .. } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

/// Bytes from a file: an aligned buffer or a read-only mapping, plus the window
/// the caller asked for.
pub struct Region {
    backing: Backing,
    start: usize,
    len: usize,
}

impl Region {
    /// `len` bytes written by `f`.
    pub fn filled(len: usize, f: impl FnOnce(&mut [u8])) -> Self {
        let mut buf = AlignedBuf::new(len);
        f(&mut buf.as_mut()[..len]);
        Self {
            backing: Backing::Buf(buf),
            start: 0,
            len,
        }
    }

    /// Pin the memory so the OS neither compresses nor swaps it out. False if refused.
    pub fn lock(&self) -> bool {
        #[cfg(unix)]
        match &self.backing {
            Backing::Buf(b) => unsafe { libc::mlock(b.ptr.cast(), b.len) == 0 },
            Backing::Map { ptr, len, .. } => {
                *len == 0 || unsafe { libc::mlock(ptr.cast(), *len) == 0 }
            }
        }
        #[cfg(not(unix))]
        false
    }
}

impl Deref for Region {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.backing.as_slice()[self.start..self.start + self.len]
    }
}

#[cfg(unix)]
fn page_size() -> usize {
    let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    assert!(p > 0, "sysconf(_SC_PAGESIZE) failed");
    p as usize
}

#[cfg(target_os = "linux")]
fn is_wsl2() -> bool {
    static WSL2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WSL2.get_or_init(|| {
        std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .is_ok_and(|release| release.contains("microsoft-standard-WSL2"))
    })
}

/// A file opened for uncached positional reads and (on Unix) read-only mappings.
/// Safe to share across threads.
pub struct DirectFile {
    file: File,
    #[cfg(unix)]
    cached: File,
    #[cfg(unix)]
    mapping: Arc<FileMap>,
    size: u64,
}

impl DirectFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = open_uncached(path)?;
        let size = file.metadata()?.len();
        #[cfg(unix)]
        let cached = File::open(path)?;
        #[cfg(unix)]
        let mapping = {
            use std::os::fd::AsRawFd;
            #[cfg(target_os = "linux")]
            // Disable readahead on cached reads; unlike MADV_RANDOM this does not
            // affect mapping reclaim recency.
            unsafe {
                libc::posix_fadvise(cached.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
            }
            if size == 0 {
                Arc::new(FileMap {
                    ptr: std::ptr::NonNull::dangling().as_ptr(),
                    len: 0,
                })
            } else {
                let len = usize::try_from(size).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file too large to map")
                })?;
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        len,
                        libc::PROT_READ,
                        libc::MAP_SHARED,
                        cached.as_raw_fd(),
                        0,
                    )
                };
                if ptr == libc::MAP_FAILED {
                    return Err(io::Error::last_os_error());
                }
                // Skip MADV_RANDOM on Linux: VM_RAND_READ disables reclaim recency,
                // and `map` pre-fills pages via `read` so faults are minor anyway.
                #[cfg(not(target_os = "linux"))]
                unsafe {
                    libc::madvise(ptr, len, libc::MADV_RANDOM);
                }
                Arc::new(FileMap {
                    ptr: ptr.cast(),
                    len,
                })
            }
        };
        Ok(Self {
            file,
            #[cfg(unix)]
            cached,
            #[cfg(unix)]
            mapping,
            size,
        })
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// Read `len` bytes at `offset`, bypassing the page cache.
    pub fn read(&self, offset: u64, len: usize) -> io::Result<Region> {
        let past_end = || io::Error::new(io::ErrorKind::UnexpectedEof, "read past end of file");
        if offset.checked_add(len as u64).is_none_or(|e| e > self.size) {
            return Err(past_end());
        }
        let a = ALIGN as u64;
        let start = offset / a * a;
        let end = (offset + len as u64).div_ceil(a) * a;
        let mut buf = AlignedBuf::new((end - start) as usize);
        // The last sector may run past EOF: read what exists, check we got our range.
        let want = (end.min(self.size.div_ceil(a) * a) - start) as usize;
        let got = read_full(&self.file, &mut buf.as_mut()[..want], start, self.size)?;
        if (got as u64) < offset + len as u64 - start {
            return Err(past_end());
        }
        Ok(Region {
            backing: Backing::Buf(buf),
            start: (offset - start) as usize,
            len,
        })
    }

    /// Return `len` bytes at `offset` from the whole-file mapping, prefaulting
    /// the requested range before returning it to the compute threads.
    #[cfg(unix)]
    pub fn map(&self, offset: u64, len: usize) -> io::Result<Region> {
        let past_end = || io::Error::new(io::ErrorKind::UnexpectedEof, "read past end of file");
        if offset.checked_add(len as u64).is_none_or(|e| e > self.size) {
            return Err(past_end());
        }
        if len == 0 {
            return Ok(Region {
                backing: Backing::Map {
                    _owner: Arc::clone(&self.mapping),
                    ptr: self.mapping.ptr,
                    len: 0,
                },
                start: 0,
                len: 0,
            });
        }
        let page = page_size();
        let p = page as u64;
        let start = offset / p * p;
        let head = (offset - start) as usize;
        let map_len = head + len;
        let base = unsafe { self.mapping.ptr.add(start as usize) };
        let region = Region {
            backing: Backing::Map {
                _owner: Arc::clone(&self.mapping),
                ptr: base,
                len: map_len,
            },
            start: head,
            len,
        };
        let shortened = || {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "file shorter than when it was opened",
            )
        };
        // WSL2's virtual disk has a large readahead window. Ask the kernel to
        // load the requested pages, then wait for and install them in the
        // mapping without copying the expert through a scratch buffer.
        // Older kernels may not support POPULATE_READ; keep the buffered path.
        #[cfg(target_os = "linux")]
        if is_wsl2()
            // SAFETY: `base` is page-aligned and the range is in the live mapping.
            && unsafe {
                libc::madvise(base.cast(), map_len, libc::MADV_WILLNEED) == 0
                    && libc::madvise(base.cast(), map_len, libc::MADV_POPULATE_READ) == 0
            }
        {
            // The last partial page can still fault in after a truncation.
            if self.cached.metadata()?.len() < offset + len as u64 {
                return Err(shortened());
            }
            return Ok(region);
        }
        // Fill the OS page cache with one large buffered read before touching
        // the mapping, so the touch loop only takes minor faults. A per-thread
        // scratch buffer avoids pinning up to `POOL_MAX` (256 MB) of anonymous
        // buffers for transient page-cache prefills.
        let want = (map_len as u64).min(self.size - start) as usize;
        std::thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        SCRATCH.with(|cell| -> io::Result<()> {
            let mut buf = cell.borrow_mut();
            if buf.len() < want {
                buf.resize(want, 0);
            }
            // A file cut short since `open` would fault (SIGBUS) in the touch
            // loop below: fail the read instead.
            if read_full(&self.cached, &mut buf[..want], start, self.size)? < want {
                return Err(shortened());
            }
            Ok(())
        })?;
        unsafe {
            let mut i = 0;
            while i < map_len {
                let _ = std::ptr::read_volatile(base.add(i));
                i += page;
            }
        }
        Ok(region)
    }

    /// Map `len` bytes at `offset` read-only; falls back to [`Self::read`] on
    /// non-Unix platforms.
    #[cfg(not(unix))]
    pub fn map(&self, offset: u64, len: usize) -> io::Result<Region> {
        self.read(offset, len)
    }
}

/// Positional read until `buf` is full or the file's end `eof`. Returns bytes read.
fn read_full(file: &File, buf: &mut [u8], offset: u64, eof: u64) -> io::Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        let n = pread(file, &mut buf[done..], offset + done as u64)?;
        done += n;
        // Stop at EOF before asking again: the next offset is unaligned, which
        // O_DIRECT and FILE_FLAG_NO_BUFFERING refuse with EINVAL.
        if n == 0 || offset + done as u64 >= eof {
            break;
        }
    }
    Ok(done)
}

#[cfg(unix)]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    loop {
        match file.read_at(buf, offset) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            r => return r,
        }
    }
}

/// An overlapped read with its own event, waited for here. On a handle opened
/// for synchronous I/O, Windows serializes every read of the handle, so the
/// I/O pool's threads would take turns; overlapped reads run side by side.
#[cfg(windows)]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_HANDLE_EOF, ERROR_IO_PENDING, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::CreateEventW;

    /// One event per I/O thread, reused across reads. Creating and closing a
    /// kernel handle for every expert read costs thousands of extra syscalls
    /// per generated token on a cache miss.
    struct Event(HANDLE);
    impl Drop for Event {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }
    thread_local! {
        static EVENT: std::cell::RefCell<Option<Event>> = const { std::cell::RefCell::new(None) };
    }

    let h = file.as_raw_handle() as _;
    // At most 1 GiB per call (a multiple of the sector size); read_full loops.
    let len = buf.len().min(1 << 30) as u32;
    EVENT.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let e = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            if e.is_null() {
                return Err(io::Error::last_os_error());
            }
            *slot = Some(Event(e));
        }
        let event = slot.as_ref().unwrap().0;
        unsafe {
            let mut ov: OVERLAPPED = std::mem::zeroed();
            ov.Anonymous.Anonymous.Offset = offset as u32;
            ov.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
            ov.hEvent = event;
            let mut n = 0u32;
            let started = ReadFile(h, buf.as_mut_ptr(), len, std::ptr::null_mut(), &mut ov) != 0
                || io::Error::last_os_error().raw_os_error() == Some(ERROR_IO_PENDING as i32);
            if started && GetOverlappedResult(h, &ov, &mut n, 1) != 0 {
                Ok(n as usize)
            } else {
                match io::Error::last_os_error() {
                    e if e.raw_os_error() == Some(ERROR_HANDLE_EOF as i32) => Ok(0),
                    e => Err(e),
                }
            }
        }
    })
}

#[cfg(target_os = "linux")]
fn open_uncached(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let direct = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path);
    // tmpfs and some filesystems refuse O_DIRECT: fall back to dropping cache hints.
    direct.or_else(|_| {
        let f = File::open(path)?;
        use std::os::fd::AsRawFd;
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        Ok(f)
    })
}

#[cfg(target_os = "macos")]
fn open_uncached(path: &Path) -> io::Result<File> {
    use std::os::fd::AsRawFd;
    let f = File::open(path)?;
    // F_NOCACHE: reads skip the unified buffer cache (pages already cached are still used).
    if unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(f)
}

#[cfg(windows)]
fn open_uncached(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_FLAG_RANDOM_ACCESS,
    };
    // Overlapped: see `pread`. The handle is used only through `pread`.
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS)
        .open(path)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn open_uncached(path: &Path) -> io::Result<File> {
    File::open(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unaligned_reads_match_file() {
        let dir = std::env::temp_dir().join(format!("thetaspool-io-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data.bin");
        let data: Vec<u8> = (0..20_000u32).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let f = DirectFile::open(&path).unwrap();
        for (off, len) in [
            (0, 1),
            (1, 4095),
            (4095, 2),
            (4096, 4096),
            (12_345, 7_655),
            (19_999, 1),
        ] {
            assert_eq!(
                &*f.read(off, len).unwrap(),
                &data[off as usize..off as usize + len]
            );
        }
        assert!(f.read(19_999, 2).is_err());
        // Past the last sector: an error, not an underflow.
        assert!(f.read(30_000, 1).is_err());
        assert!(f.read(u64::MAX - 1, 4).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mapped_reads_match_file() {
        let dir = std::env::temp_dir().join(format!("thetaspool-io-map-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data.bin");
        let data: Vec<u8> = (0..20_000u32).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let f = DirectFile::open(&path).unwrap();
        for (off, len) in [
            (0, 0),
            (0, 1),
            (1, 4095),
            (4095, 2),
            (16_383, 2),
            (12_345, 7_655),
            (19_999, 1),
            (20_000, 0),
        ] {
            assert_eq!(
                &*f.map(off, len).unwrap(),
                &data[off as usize..off as usize + len]
            );
        }
        assert!(f.map(19_999, 2).is_err());
        assert!(f.map(30_000, 1).is_err());
        assert!(f.map(u64::MAX - 1, 4).is_err());
        // Dropping regions in either order leaves the surviving one valid.
        let a = f.map(100, 5_000).unwrap();
        let b = f.map(12_000, 6_000).unwrap();
        drop(a);
        assert_eq!(&*b, &data[12_000..18_000]);
        drop(b);

        let a = f.map(100, 5_000).unwrap();
        let b = f.map(12_000, 6_000).unwrap();
        drop(b);
        assert_eq!(&*a, &data[100..5_100]);
        // A region outliving its DirectFile keeps the mapping alive.
        drop(f);
        assert_eq!(&*a, &data[100..5_100]);
        drop(a);

        let empty = dir.join("empty.bin");
        std::fs::write(&empty, b"").unwrap();
        let ef = DirectFile::open(&empty).unwrap();
        assert!(ef.map(0, 0).unwrap().is_empty());
        drop(ef);

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn mapped_read_rejects_truncation_within_a_page() {
        let dir =
            std::env::temp_dir().join(format!("thetaspool-io-truncate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data.bin");
        std::fs::write(&path, [7; 128]).unwrap();
        let f = DirectFile::open(&path).unwrap();
        let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        writer.set_len(64).unwrap();
        let err = f.map(48, 32).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(&*f.map(48, 16).unwrap(), &[7; 16]);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
