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
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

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
/// faults of fresh memory. Bounded: past `POOL_MAX` the oldest goes back to the
/// OS, so that sizes no longer asked for do not fill it.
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
                return pool.0.remove(i);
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
        if self.len > POOL_MAX {
            return self.release();
        }
        let mut old = vec![];
        {
            let mut pool = pool();
            while pool.1 + self.len > POOL_MAX {
                let b = pool.0.remove(0);
                pool.1 -= b.len;
                old.push(b);
            }
            pool.1 += self.len;
            // Move ownership into the pool; this husk then drops as a no-op.
            let b = AlignedBuf {
                ptr: self.ptr,
                len: self.len,
            };
            self.ptr = std::ptr::null_mut();
            pool.0.push(b);
        }
        old.into_iter().for_each(AlignedBuf::free);
    }
}

impl AlignedBuf {
    /// Give a buffer back to the OS, past the pool.
    fn free(mut self) {
        self.release();
        self.ptr = std::ptr::null_mut();
    }
}

/// Give every pooled buffer back to the OS.
pub(crate) fn drain_pool() {
    let old = {
        let mut pool = pool();
        pool.1 = 0;
        std::mem::take(&mut pool.0)
    };
    old.into_iter().for_each(AlignedBuf::free);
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

/// Held while pinning or unpinning: Metal refuses to wrap a range while
/// another thread does either to a page of it.
#[cfg(target_os = "macos")]
pub(crate) fn wiring() -> std::sync::MutexGuard<'static, ()> {
    static WIRING: Mutex<()> = Mutex::new(());
    WIRING.lock().unwrap_or_else(PoisonError::into_inner)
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

    /// Undo one [`Self::lock`].
    pub fn unlock(&self) {
        #[cfg(target_os = "macos")]
        let _wiring = wiring();
        #[cfg(unix)]
        match &self.backing {
            Backing::Buf(b) => unsafe {
                libc::munlock(b.ptr.cast(), b.len);
            },
            Backing::Map { ptr, len, .. } => {
                if *len > 0 {
                    unsafe { libc::munlock(ptr.cast(), *len) };
                }
            }
        }
    }

    /// Pin the memory so the OS neither compresses nor swaps it out. False if refused.
    pub fn lock(&self) -> bool {
        #[cfg(target_os = "macos")]
        let _wiring = wiring();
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

    /// `len` bytes at `offset`, widened to `ALIGN` for a direct read.
    fn span(&self, offset: u64, len: usize) -> io::Result<Span> {
        if offset.checked_add(len as u64).is_none_or(|e| e > self.size) {
            return Err(past_end());
        }
        let a = ALIGN as u64;
        let start = offset / a * a;
        let end = (offset + len as u64).div_ceil(a) * a;
        Ok(Span {
            start,
            buf: (end - start) as usize,
            // The last sector may run past EOF: read what exists.
            want: (end.min(self.size.div_ceil(a) * a) - start) as usize,
            head: (offset - start) as usize,
            len,
        })
    }

    /// Read the `ALIGN` bytes at `offset`, a multiple of `ALIGN`, into `buf`.
    fn read_sector(&self, offset: u64, buf: &mut AlignedBuf) -> io::Result<()> {
        let buf = &mut buf.as_mut()[..ALIGN];
        if read_full(&self.file, buf, offset, self.size)? < ALIGN {
            return Err(past_end());
        }
        Ok(())
    }

    /// Read `len` bytes at `offset`, bypassing the page cache.
    pub fn read(&self, offset: u64, len: usize) -> io::Result<Region> {
        let s = self.span(offset, len)?;
        let mut buf = AlignedBuf::new(s.buf);
        let got = read_full(&self.file, &mut buf.as_mut()[..s.want], s.start, self.size)?;
        // Check we got our range.
        if got < s.head + s.len {
            return Err(past_end());
        }
        Ok(s.region(buf))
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

fn past_end() -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, "read past end of file")
}

/// A read of `len` bytes, widened to `ALIGN`.
struct Span {
    /// File offset of the buffer's first byte.
    start: u64,
    /// Bytes of buffer to allocate.
    buf: usize,
    /// Bytes to read: `buf`, less any whole sectors past the end of the file.
    want: usize,
    /// Bytes before the ones asked for.
    head: usize,
    len: usize,
}

impl Span {
    fn region(&self, buf: AlignedBuf) -> Region {
        Region {
            backing: Backing::Buf(buf),
            start: self.head,
            len: self.len,
        }
    }
}

/// The bytes of each `(file, offset, len)`, and the errors, that
/// [`DirectFile::read`] on each in order would give. On Windows all of them are
/// in flight at once.
pub fn read_parts(parts: &[(&DirectFile, u64, usize)]) -> io::Result<Vec<Region>> {
    // Whole parts: splitting them into 1 MiB or 256 KiB reads makes prompts
    // much slower on NVMe.
    read_pieces(parts, 0)
}

/// Elsewhere than Windows each part is read in turn.
#[cfg(not(windows))]
fn read_pieces(parts: &[(&DirectFile, u64, usize)], _piece: usize) -> io::Result<Vec<Region>> {
    parts
        .iter()
        .map(|&(f, off, len)| f.read(off, len))
        .collect()
}

/// One overlapped read of [`read_pieces`].
#[cfg(windows)]
struct Piece {
    part: usize,
    /// Offset in the part's buffer.
    at: usize,
    len: usize,
    handle: windows_sys::Win32::Foundation::HANDLE,
    /// Issued and not yet seen to finish: the kernel may still write.
    live: bool,
}

/// The reads in flight and all the memory the kernel writes for them. Dropping
/// it, also on unwind, first ends every live read; the fields are freed after.
#[cfg(windows)]
struct Reads {
    pieces: Vec<Piece>,
    /// One per piece. Allocated in full before the first read and reached only
    /// through `ov`.
    _ovs: Vec<windows_sys::Win32::System::IO::OVERLAPPED>,
    ov: *mut windows_sys::Win32::System::IO::OVERLAPPED,
    /// One per part, written only through the pointer each `AlignedBuf` holds.
    bufs: Vec<AlignedBuf>,
}

#[cfg(windows)]
impl Reads {
    /// Wait for piece `k`; returns the bytes it read, 0 at the end of file.
    fn wait(&mut self, k: usize) -> io::Result<usize> {
        use windows_sys::Win32::Foundation::{ERROR_HANDLE_EOF, STATUS_PENDING};
        use windows_sys::Win32::System::IO::GetOverlappedResult;

        let piece = &mut self.pieces[k];
        if !piece.live {
            // `ReadFile` itself reported the end of file.
            return Ok(0);
        }
        // SAFETY: `ov` has one element per piece and `k` indexed `pieces`.
        let ov = unsafe { self.ov.add(k) };
        let mut n = 0u32;
        // SAFETY: `ov` was passed to `ReadFile` on this handle and lives as
        // long as `self`.
        if unsafe { GetOverlappedResult(piece.handle, ov, &mut n, 1) } != 0 {
            piece.live = false;
            return Ok(n as usize);
        }
        let e = io::Error::last_os_error();
        // The read failed, or only the wait did and it is still going.
        // SAFETY: `ov` is valid; volatile because the kernel may be writing it.
        let status = unsafe { std::ptr::read_volatile(&raw const (*ov).Internal) };
        piece.live = status == STATUS_PENDING as usize;
        match e.raw_os_error() {
            Some(c) if c == ERROR_HANDLE_EOF as i32 => Ok(0),
            _ => Err(e),
        }
    }
}

#[cfg(windows)]
impl Drop for Reads {
    fn drop(&mut self) {
        use windows_sys::Win32::System::IO::CancelIoEx;

        for (k, p) in self.pieces.iter().enumerate() {
            if p.live {
                // SAFETY: the handle is open and `ov + k` is this read's. It
                // fails with ERROR_NOT_FOUND if the read has finished.
                unsafe { CancelIoEx(p.handle, self.ov.add(k)) };
            }
        }
        for k in 0..self.pieces.len() {
            if self.pieces[k].live {
                let _ = self.wait(k);
                // Freeing memory the kernel may still write is never safe.
                if self.pieces[k].live {
                    std::process::abort();
                }
            }
        }
    }
}

/// Issue every part, in pieces of at most `piece` bytes (0 = whole parts; only
/// tests split them), then wait for all.
#[cfg(windows)]
fn read_pieces(parts: &[(&DirectFile, u64, usize)], piece: usize) -> io::Result<Vec<Region>> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_HANDLE_EOF, ERROR_IO_PENDING};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::OVERLAPPED;

    /// As in `pread`: a single `ReadFile` takes at most 1 GiB.
    const MOST: usize = 1 << 30;
    let piece = if piece == 0 {
        MOST
    } else {
        piece.min(MOST).next_multiple_of(ALIGN)
    };

    // Up to the first part out of range: an earlier read's error comes first.
    let mut spans = Vec::with_capacity(parts.len());
    let mut out_of_range = None;
    for &(f, off, len) in parts {
        match f.span(off, len) {
            Ok(s) => spans.push(s),
            Err(e) => {
                out_of_range = Some(e);
                break;
            }
        }
    }

    let mut pieces = vec![];
    for (part, (s, &(f, ..))) in spans.iter().zip(parts).enumerate() {
        for at in (0..s.want).step_by(piece) {
            pieces.push(Piece {
                part,
                at,
                len: piece.min(s.want - at),
                handle: f.file.as_raw_handle() as _,
                live: false,
            });
        }
    }
    // Event 0 is `pread`'s, which finishes a short read below.
    let events: Vec<_> = with_events(pieces.len() + 1, |e| {
        e[1..=pieces.len()].iter().map(|e| e.0).collect()
    })?;
    // SAFETY: all-zero is a valid `OVERLAPPED`.
    let mut ovs: Vec<OVERLAPPED> = (0..pieces.len())
        .map(|_| unsafe { std::mem::zeroed() })
        .collect();
    let mut reads = Reads {
        ov: ovs.as_mut_ptr(),
        _ovs: ovs,
        bufs: spans.iter().map(|s| AlignedBuf::new(s.buf)).collect(),
        pieces,
    };

    let mut issue_error = None;
    for (k, event) in events.into_iter().enumerate() {
        let p = &mut reads.pieces[k];
        let offset = spans[p.part].start + p.at as u64;
        // SAFETY: `ov` has one element per piece, and no read uses this one yet.
        // The buffer holds `want` bytes or more and `at + len <= want`, so the
        // kernel writes in bounds, to a range no other piece has. `reads` keeps
        // the `OVERLAPPED` and the buffer until the read has finished, and the
        // event is this piece's alone until then.
        let started = unsafe {
            let ov = reads.ov.add(k);
            (*ov).Anonymous.Anonymous.Offset = offset as u32;
            (*ov).Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
            (*ov).hEvent = event;
            ReadFile(
                p.handle,
                reads.bufs[p.part].ptr.add(p.at),
                p.len as u32,
                std::ptr::null_mut(),
                ov,
            ) != 0
        };
        if started {
            p.live = true;
            continue;
        }
        let e = io::Error::last_os_error();
        match e.raw_os_error() {
            Some(c) if c == ERROR_IO_PENDING as i32 => p.live = true,
            Some(c) if c == ERROR_HANDLE_EOF as i32 => {}
            _ => {
                issue_error = Some((k, e));
                break;
            }
        }
    }

    let mut k = 0;
    for (part, (s, &(f, ..))) in spans.iter().zip(parts).enumerate() {
        // Bytes read without a gap from `s.start`.
        let (mut got, mut whole) = (0, true);
        while reads.pieces.get(k).is_some_and(|p| p.part == part) {
            if let Some((_, e)) = issue_error.take_if(|(failed, _)| *failed == k) {
                return Err(e);
            }
            let mut n = reads.wait(k)?;
            let Piece { at, len, .. } = reads.pieces[k];
            let next = s.start + (at + n) as u64;
            // A short read before the end of the file: finish it, as `read` does.
            if n > 0 && n < len && next < f.size {
                // SAFETY: in bounds as above. This piece's read has finished
                // and no other writes this range.
                let rest = unsafe {
                    std::slice::from_raw_parts_mut(reads.bufs[part].ptr.add(at + n), len - n)
                };
                n += read_full(&f.file, rest, next, f.size)?;
            }
            if whole {
                got += n;
                whole = n == len;
            }
            k += 1;
        }
        if got < s.head + s.len {
            return Err(past_end());
        }
    }
    if let Some(e) = out_of_range {
        return Err(e);
    }
    // Every piece has been waited for.
    let bufs = std::mem::take(&mut reads.bufs);
    Ok(spans.iter().zip(bufs).map(|(s, b)| s.region(b)).collect())
}

// Keeping the drive awake. Measured on an NVMe drive (Windows, direct reads):
// after 50-75 ms without a read it drops into a low-power state and the next
// read takes about 10 ms longer (13 MB: 4.1 ms back to back, 15 ms after a
// 100 ms pause). A 4 KB read every 5 to 40 ms brings that back to 4.7-4.9 ms.
// gpt-oss misses under one expert per 100 ms token, so nearly every miss pays
// the wake-up. This trades a little SSD power, only while generating, for
// 10 ms per isolated miss.
/// Read once the drive has been idle this long. Windows rounds the wait up to
/// its timer tick (about 15.6 ms), so the real gap stays under about 41 ms.
const IDLE: Duration = Duration::from_millis(25);
/// Stop when no expert has been requested for this long ...
const REQUESTS_FOR: Duration = Duration::from_millis(250);
/// ... or none has had to be read from disk for this long.
const MISS_FOR: Duration = Duration::from_secs(2);

#[derive(Debug, PartialEq)]
enum Act {
    Read,
    Wait(Duration),
    /// Until the next miss.
    Sleep,
}

/// What the keep-awake thread does next, from the time since the last read,
/// expert request and miss.
fn decide(since_read: Duration, since_request: Duration, since_miss: Duration) -> Act {
    if since_request >= REQUESTS_FOR || since_miss >= MISS_FOR {
        Act::Sleep
    } else if since_read >= IDLE {
        Act::Read
    } else {
        Act::Wait(IDLE - since_read)
    }
}

/// What [`KeepAwake`] and its thread share. Times are nanoseconds since `base`.
pub struct Activity {
    base: Instant,
    last_read: AtomicU64,
    last_request: AtomicU64,
    last_miss: AtomicU64,
    /// Misses so far.
    misses: AtomicU64,
    /// The file of the latest miss.
    file: AtomicUsize,
    /// The thread is waiting with no timeout, or about to.
    asleep: AtomicBool,
    stop: AtomicBool,
    lock: Mutex<()>,
    wake: Condvar,
    #[cfg(test)]
    reads: AtomicUsize,
}

// Every atomic here is SeqCst. That is what rules out a lost wake-up: a miss
// stores `misses` and then loads `asleep`, the thread stores `asleep` and then
// loads `misses`, so at least one of the two sees the other's store.
impl Activity {
    fn now(&self) -> u64 {
        self.base.elapsed().as_nanos() as u64
    }

    /// An expert read starts or has finished.
    pub fn read_now(&self) {
        self.last_read.fetch_max(self.now(), SeqCst);
    }

    /// `failed` is the miss count at the last failed read.
    fn next(&self, failed: u64) -> Act {
        if self.misses.load(SeqCst) == failed {
            return Act::Sleep;
        }
        let now = self.now();
        let since = |t: &AtomicU64| Duration::from_nanos(now.saturating_sub(t.load(SeqCst)));
        decide(
            since(&self.last_read),
            since(&self.last_request),
            since(&self.last_miss),
        )
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The keep-awake thread.
    fn run(&self, files: &[DirectFile]) {
        let mut buf = AlignedBuf::new(ALIGN);
        let (mut failed, mut seed) = (0, 0u64);
        let mut lock = self.lock();
        // `stop` is checked with the lock held right before each wait, and set
        // before the lock is taken to notify: it cannot be missed.
        while !self.stop.load(SeqCst) {
            match self.next(failed) {
                Act::Sleep => {
                    self.asleep.store(true, SeqCst);
                    let seen = self.misses.load(SeqCst);
                    // Look again: a miss may have come before `asleep` was set.
                    if self.next(failed) == Act::Sleep {
                        // Only the next miss ends it: not a spurious wake-up.
                        while self.misses.load(SeqCst) == seen && !self.stop.load(SeqCst) {
                            lock = self.wake.wait(lock).unwrap_or_else(PoisonError::into_inner);
                        }
                    }
                    self.asleep.store(false, SeqCst);
                }
                Act::Wait(d) => {
                    lock = self
                        .wake
                        .wait_timeout(lock, d)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
                Act::Read => {
                    drop(lock);
                    let misses = self.misses.load(SeqCst);
                    let f = &files[self.file.load(SeqCst)];
                    let sectors = f.size / ALIGN as u64;
                    // A different place each time, so the drive cannot answer
                    // from a small cache.
                    seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let ok = sectors > 0 && {
                        #[cfg(test)]
                        self.reads.fetch_add(1, SeqCst);
                        let offset = (seed >> 20) % sectors * ALIGN as u64;
                        f.read_sector(offset, &mut buf).is_ok()
                    };
                    if !ok {
                        // Quiet until the next miss.
                        failed = misses;
                    }
                    self.read_now();
                    lock = self.lock();
                }
            }
        }
    }
}

/// A thread that reads 4 KiB from the experts' drive whenever it has been idle
/// for [`IDLE`] while experts are being streamed. It starts on the first miss
/// and is joined on drop.
pub struct KeepAwake {
    files: Arc<Vec<DirectFile>>,
    activity: Arc<Activity>,
    thread: OnceLock<Option<JoinHandle<()>>>,
}

impl KeepAwake {
    pub fn new(files: Arc<Vec<DirectFile>>) -> Self {
        Self {
            files,
            activity: Arc::new(Activity {
                base: Instant::now(),
                last_read: AtomicU64::new(0),
                last_request: AtomicU64::new(0),
                last_miss: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                file: AtomicUsize::new(0),
                asleep: AtomicBool::new(false),
                stop: AtomicBool::new(false),
                lock: Mutex::new(()),
                wake: Condvar::new(),
                #[cfg(test)]
                reads: AtomicUsize::new(0),
            }),
            thread: OnceLock::new(),
        }
    }

    /// Where expert reads report, from their own threads.
    pub fn activity(&self) -> Arc<Activity> {
        self.activity.clone()
    }

    /// Experts were requested; `miss` is the file of one that has to be read
    /// from disk.
    pub fn requested(&self, miss: Option<usize>) {
        let a = &*self.activity;
        let now = a.now();
        a.last_request.store(now, SeqCst);
        let Some(file) = miss else { return };
        a.file.store(file, SeqCst);
        // That read is starting.
        a.last_read.fetch_max(now, SeqCst);
        a.last_miss.store(now, SeqCst);
        a.misses.fetch_add(1, SeqCst);
        self.thread.get_or_init(|| {
            let (files, activity) = (self.files.clone(), self.activity.clone());
            std::thread::Builder::new()
                .name("ts-keep-awake".into())
                .spawn(move || activity.run(&files))
                .ok()
        });
        if a.asleep.load(SeqCst) {
            // With the lock, the thread is either waiting or has yet to look.
            let _lock = a.lock();
            a.wake.notify_one();
        }
    }
}

impl Drop for KeepAwake {
    fn drop(&mut self) {
        self.activity.stop.store(true, SeqCst);
        {
            let _lock = self.activity.lock();
            self.activity.wake.notify_one();
        }
        if let Some(Some(t)) = self.thread.take() {
            let _ = t.join();
        }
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

/// A manual-reset event, closed with its thread.
#[cfg(windows)]
struct Event(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the handle is this event's own; no read outlives the call
        // that used it, so none refers to it now.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
    }
}

/// `f` of this I/O thread's events, at least `n` of them. They are reused
/// across reads: creating and closing a kernel handle for every expert read
/// costs thousands of extra syscalls per generated token on a cache miss.
/// The list only grows, so its handles stay open while the thread lives.
#[cfg(windows)]
fn with_events<T>(n: usize, f: impl FnOnce(&[Event]) -> T) -> io::Result<T> {
    use windows_sys::Win32::System::Threading::CreateEventW;

    thread_local! {
        static EVENTS: std::cell::RefCell<Vec<Event>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    EVENTS.with(|cell| {
        let mut events = cell.borrow_mut();
        while events.len() < n {
            // SAFETY: no attributes and no name; the handle is checked below.
            let e = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            if e.is_null() {
                return Err(io::Error::last_os_error());
            }
            events.push(Event(e));
        }
        Ok(f(&events))
    })
}

/// An overlapped read with its own event, waited for here. On a handle opened
/// for synchronous I/O, Windows serializes every read of the handle, so the
/// I/O pool's threads would take turns; overlapped reads run side by side.
#[cfg(windows)]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_HANDLE_EOF, ERROR_IO_PENDING};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};

    let h = file.as_raw_handle() as _;
    // At most 1 GiB per call (a multiple of the sector size); read_full loops.
    let len = buf.len().min(1 << 30) as u32;
    let event = with_events(1, |e| e[0].0)?;
    // SAFETY: `ov` and `buf` outlive the read: `GetOverlappedResult` waits for it.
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

    /// A temporary directory, removed on drop.
    struct Dir(std::path::PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!("thetaspool-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }

        /// A file of `len` patterned bytes.
        fn file(&self, name: &str, len: usize, step: usize) -> (std::path::PathBuf, Vec<u8>) {
            let data: Vec<u8> = (0..len)
                .map(|i| ((i * step + i / 4096) % 251) as u8)
                .collect();
            let path = self.0.join(name);
            std::fs::write(&path, &data).unwrap();
            (path, data)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const PIECES: [usize; 3] = [4096, 64 << 10, 0];

    fn check_parts(parts: &[(&DirectFile, u64, usize)], data: &[&[u8]], piece: usize) {
        let got = read_pieces(parts, piece).unwrap();
        assert_eq!(got.len(), parts.len());
        for ((r, &(f, off, len)), d) in got.iter().zip(parts).zip(data) {
            assert!(**r == d[off as usize..off as usize + len], "{off}+{len}");
            assert!(**r == *f.read(off, len).unwrap());
        }
    }

    #[test]
    fn read_parts_matches_read() {
        let dir = Dir::new("parts");
        let (pa, a) = dir.file("a.bin", 700_003, 7);
        let (pb, b) = dir.file("b.bin", 90_001, 13);
        let fa = DirectFile::open(&pa).unwrap();
        let fb = DirectFile::open(&pb).unwrap();
        let parts = [
            (&fa, 1, 1),
            (&fb, 4095, 2),
            (&fa, 12_345, 300_000),
            (&fa, 0, 0),
            (&fb, 5, 0),
            (&fa, 8192, 8192),
            (&fa, 690_000, 10_003),
            (&fb, 0, 90_001),
            (&fb, 90_000, 1),
            (&fa, 700_003, 0),
        ];
        let data = [&a, &b, &a, &a, &b, &a, &a, &b, &b, &a].map(|v| v.as_slice());
        for piece in PIECES.into_iter().chain([1, 6000]) {
            check_parts(&parts, &data, piece);
        }
        assert!(read_parts(&[]).unwrap().is_empty());
        let got = read_parts(&[(&fa, 3, 500_000)]).unwrap();
        assert!(*got[0] == a[3..500_003]);
    }

    #[test]
    fn read_parts_fails_cleanly() {
        let dir = Dir::new("parts-err");
        let (pa, a) = dir.file("a.bin", 700_003, 7);
        let (pb, b) = dir.file("b.bin", 400_000, 13);
        let fa = DirectFile::open(&pa).unwrap();
        let fb = DirectFile::open(&pb).unwrap();
        let good = [(&fa, 7, 600_000), (&fa, 9_000, 100)];
        let data = [a.as_slice(), a.as_slice()];
        // Cut `b` short after it was opened: its read fails while the reads of
        // the parts listed after it are still in flight.
        let writer = std::fs::OpenOptions::new().write(true).open(&pb).unwrap();
        writer.set_len(100_000).unwrap();
        for piece in PIECES {
            for parts in [
                [good[0], good[1], (&fa, 700_000, 4)],
                [good[0], (&fa, u64::MAX - 1, 4), good[1]],
                [(&fb, 0, 400_000), good[0], good[0]],
                [good[0], (&fb, 200_000, 10), good[1]],
            ] {
                let e = read_pieces(&parts, piece).err().unwrap();
                // The same error as reading them in order.
                let want = parts.iter().find_map(|&(f, o, l)| f.read(o, l).err());
                let want = want.unwrap();
                assert_eq!(e.kind(), want.kind(), "{e} / {want}");
                assert_eq!(e.raw_os_error(), want.raw_os_error());
            }
            for _ in 0..20 {
                check_parts(&good, &data, piece);
                check_parts(&[(&fb, 1, 90_000)], &[b.as_slice()], piece);
            }
        }
    }

    #[test]
    fn read_parts_from_several_threads() {
        let dir = Dir::new("parts-mt");
        let (pa, a) = dir.file("a.bin", 200_003, 7);
        let (pb, b) = dir.file("b.bin", 100_001, 13);
        let fa = DirectFile::open(&pa).unwrap();
        let fb = DirectFile::open(&pb).unwrap();
        std::thread::scope(|s| {
            for t in 0..4u64 {
                let (a, b, fa, fb) = (&a, &b, &fa, &fb);
                s.spawn(move || {
                    for r in 0..15 {
                        let off = t * 1000 + r * 37;
                        let parts = [(fa, off, 150_000), (fb, off, 60_000), (fa, off, 10)];
                        let data = [a.as_slice(), b.as_slice(), a.as_slice()];
                        check_parts(&parts, &data, PIECES[(t + r) as usize % 3]);
                    }
                });
            }
        });
    }

    #[test]
    fn keep_awake_decisions() {
        let ms = Duration::from_millis;
        // A recent read: wait until the drive has been idle long enough.
        assert_eq!(decide(ms(0), ms(0), ms(0)), Act::Wait(IDLE));
        assert_eq!(decide(ms(10), ms(100), ms(500)), Act::Wait(IDLE - ms(10)));
        // An idle drive.
        assert_eq!(decide(IDLE, ms(0), ms(0)), Act::Read);
        assert_eq!(decide(ms(900), ms(249), ms(1999)), Act::Read);
        // No miss for 2 s.
        assert_eq!(decide(ms(900), ms(0), MISS_FOR), Act::Sleep);
        assert_eq!(decide(ms(0), ms(0), ms(5000)), Act::Sleep);
        // Requests stopped.
        assert_eq!(decide(ms(900), REQUESTS_FOR, ms(300)), Act::Sleep);
        assert_eq!(decide(ms(0), ms(1000), ms(1000)), Act::Sleep);
    }

    /// Call `step` every millisecond until it says to stop. These tests wait
    /// for the thread to get somewhere, never for a length of time.
    fn until(what: &str, mut step: impl FnMut() -> bool) {
        let t = Instant::now();
        while !step() {
            assert!(t.elapsed() < Duration::from_secs(60), "never {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn keep_awake_thread_follows_requests() {
        let dir = Dir::new("awake");
        let (path, _) = dir.file("a.bin", 64 << 10, 7);
        let k = KeepAwake::new(Arc::new(vec![DirectFile::open(&path).unwrap()]));
        let reads = || k.activity.reads.load(SeqCst);
        // Hits alone start nothing.
        k.requested(None);
        assert!(k.thread.get().is_none());
        for _ in 0..2 {
            let before = reads();
            k.requested(Some(0));
            until("read while experts are requested", || {
                // Hits keep it reading; a miss again if the last one got old.
                // (A miss every time would keep putting the next read off.)
                let asleep = k.activity.asleep.load(SeqCst);
                k.requested(asleep.then_some(0));
                reads() >= before + 3
            });
            // Requests stop: past `REQUESTS_FOR` it sleeps.
            std::thread::sleep(REQUESTS_FOR);
            until("asleep", || k.activity.asleep.load(SeqCst));
            // Only a miss wakes it.
            let stopped = reads();
            k.requested(None);
            assert!(k.activity.asleep.load(SeqCst));
            assert_eq!(reads(), stopped);
        }
        // Returns once the thread, asleep, has ended.
        drop(k);
    }

    #[test]
    fn keep_awake_is_quiet_after_a_failed_read() {
        let dir = Dir::new("awake-err");
        let (path, _) = dir.file("a.bin", 64 << 10, 7);
        let k = KeepAwake::new(Arc::new(vec![DirectFile::open(&path).unwrap()]));
        // Cut short after it was opened: every read fails.
        let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        writer.set_len(0).unwrap();
        for tries in 1..=2 {
            k.requested(Some(0));
            until("asleep after a failed read", || {
                k.requested(None);
                k.activity.reads.load(SeqCst) == tries && k.activity.asleep.load(SeqCst)
            });
        }
        // Dropped while it may be in either wait.
        k.requested(Some(0));
        drop(k);
    }
}
