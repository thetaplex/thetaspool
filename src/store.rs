//! `Store`: a growable f32 buffer in page-aligned memory, used for sequence
//! state (DeltaNet states, attention keys and values). The CPU reads and
//! writes it as a slice; on macOS the GPU reads and writes the same memory
//! through a no-copy Metal buffer, so either backend can work on one state.
//! On CUDA, kernels may update the GPU copy in place and leave the RAM copy
//! stale until something reads or mutates it on the CPU.

use crate::io::AlignedBuf;
use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
#[cfg(feature = "cuda")]
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

#[cfg(feature = "cuda")]
struct CudaStore {
    /// Before `gpu`, to be back in its pool before the last `Arc` empties it.
    buf: crate::cuda::DevBuf,
    gpu: Arc<crate::cuda::Cuda>,
    /// Leading values in `buf` that reflect CPU writes (`gpu_clean..len` need
    /// upload before GPU use).
    gpu_clean: usize,
    /// First value where the GPU copy is newer than RAM (`usize::MAX` when RAM
    /// is up to date). Invariant: `ram_dirty < len` implies `gpu_clean == len`.
    ram_dirty: AtomicUsize,
    /// Serialises lazy GPU -> RAM downloads inside `Deref::deref`.
    sync: Mutex<()>,
}

#[derive(Default)]
pub struct Store {
    /// The Metal buffer over `buf`, made on first GPU use, and what frees
    /// `buf` once GPU work that may use it is done (see `retire`).
    #[cfg(target_os = "macos")]
    gpu: Option<(crate::metal::Wrapped, crate::metal::Reclaim)>,
    buf: UnsafeCell<Option<AlignedBuf>>,
    len: usize,
    /// The CUDA copy, when used on an NVIDIA GPU.
    #[cfg(feature = "cuda")]
    dev: Option<CudaStore>,
}

// SAFETY: `buf` is only mutated through `&self` inside `sync_host`, serialised
// by `CudaStore::sync` before any `&[f32]` is handed out via `Deref`.
unsafe impl Sync for Store {}

impl Store {
    pub fn zeros(n: usize) -> Self {
        let mut s = Self::default();
        s.resize(n);
        s
    }

    pub fn from_slice(x: &[f32]) -> Self {
        let mut s = Self::default();
        s.extend_from_slice(x);
        s
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn cap(&mut self) -> usize {
        self.buf.get_mut().as_ref().map_or(0, |b| b.len() / 4)
    }

    /// Room for at least `n` values, keeping the contents.
    pub fn reserve_total(&mut self, n: usize) {
        if n <= self.cap() {
            return;
        }
        let cap = n.max(2 * self.cap()).max(1024);
        let mut buf = AlignedBuf::new(cap * 4);
        let copy = self.len * 4;
        buf.as_mut_slice()[..copy].copy_from_slice(&self.bytes()[..copy]);
        self.retire();
        *self.buf.get_mut() = Some(buf);
    }

    /// Let go of `buf`. Once the GPU has seen it, submitted work may still
    /// read or write it (a batch that unwinds drops its outputs before it
    /// waits), so it is freed only when that work is done.
    fn retire(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some((_, r)) = self.gpu.take()
            && let Some(b) = self.buf.get_mut().take()
        {
            r.later(b);
        }
        *self.buf.get_mut() = None;
    }

    fn bytes(&mut self) -> &[u8] {
        self.buf.get_mut().as_deref().unwrap_or(&[])
    }

    /// Download any values updated on the CUDA GPU back into RAM.
    #[cfg(feature = "cuda")]
    fn sync_host(&self) {
        let Some(c) = &self.dev else { return };
        if c.ram_dirty.load(Ordering::Acquire) >= self.len {
            return;
        }
        let _guard = c.sync.lock().unwrap();
        let dirty = c.ram_dirty.load(Ordering::Acquire);
        if dirty < self.len {
            // SAFETY: `self.buf` has capacity >= `self.len`; `c.sync` serialises
            // concurrent readers, and no `&[f32]` exists while `ram_dirty < self.len`.
            let dst = unsafe {
                let b = (*self.buf.get()).as_mut().expect("Store host buffer");
                &mut b.as_mut_slice()[dirty * 4..self.len * 4]
            };
            c.gpu.read_into(c.buf.ptr() + 4 * dirty as u64, dst);
            c.ram_dirty.store(usize::MAX, Ordering::Release);
        }
    }

    /// Set the length to `n`; new values are zero.
    pub fn resize(&mut self, n: usize) {
        #[cfg(feature = "cuda")]
        self.sync_host();
        self.reserve_total(n);
        let old = self.len;
        self.len = n;
        self.stale(old);
        if n > old {
            self.raw_mut()[old..].fill(0.0);
        }
    }

    pub fn truncate(&mut self, n: usize) {
        self.len = self.len.min(n);
        self.stale(n);
        #[cfg(feature = "cuda")]
        if let Some(c) = &mut self.dev
            && *c.ram_dirty.get_mut() >= self.len
        {
            *c.ram_dirty.get_mut() = usize::MAX;
        }
    }

    pub fn extend_from_slice(&mut self, x: &[f32]) {
        #[cfg(feature = "cuda")]
        self.sync_host();
        let old = self.len;
        self.reserve_total(old + x.len());
        self.len += x.len();
        self.stale(old);
        self.raw_mut()[old..].copy_from_slice(x);
    }

    /// Values from `n` on may differ from the CUDA copy.
    #[allow(unused_variables)]
    fn stale(&mut self, n: usize) {
        #[cfg(feature = "cuda")]
        if let Some(c) = &mut self.dev {
            c.gpu_clean = c.gpu_clean.min(n);
        }
    }

    /// This store's values on the CUDA GPU, copying what changed since the
    /// last call.
    #[cfg(feature = "cuda")]
    pub fn cuda(&mut self, g: &Arc<crate::cuda::Cuda>) -> u64 {
        let len = self.len;
        let cap = self.cap().max(len).max(1);
        if let Some(c) = &mut self.dev {
            if c.buf.bytes() < len * 4 {
                let next = g.buf(cap * 4);
                let keep = c.gpu_clean.min(len);
                g.copy_d2d(next.ptr(), c.buf.ptr(), keep * 4);
                c.buf = next;
                c.gpu_clean = keep;
            }
        } else {
            self.dev = Some(CudaStore {
                gpu: g.clone(),
                buf: g.buf(cap * 4),
                gpu_clean: 0,
                ram_dirty: AtomicUsize::new(usize::MAX),
                sync: Mutex::new(()),
            });
        }
        let c = self.dev.as_mut().unwrap();
        let p = c.buf.ptr();
        if c.gpu_clean < len {
            let host = match self.buf.get_mut() {
                Some(b) => unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f32>(), len) },
                None => &[],
            };
            g.put(p + 4 * c.gpu_clean as u64, &host[c.gpu_clean..len]);
            c.gpu_clean = len;
        }
        p
    }

    /// Like `cuda`, for kernels that overwrite `dirty_from..len` on the GPU.
    /// The RAM copy is marked stale and only downloaded when read on the CPU.
    #[cfg(feature = "cuda")]
    pub fn cuda_mut(&mut self, g: &Arc<crate::cuda::Cuda>, dirty_from: usize) -> u64 {
        let p = self.cuda(g);
        let c = self.dev.as_mut().unwrap();
        let d = c.ram_dirty.get_mut();
        *d = (*d).min(dirty_from);
        p
    }

    /// Truncate to `old_len` and grow to `old_len + add` for a kernel that
    /// writes `old_len..old_len + add` on the GPU, without copying through RAM.
    #[cfg(feature = "cuda")]
    pub fn cuda_append(&mut self, g: &Arc<crate::cuda::Cuda>, old_len: usize, add: usize) -> u64 {
        self.truncate(old_len);
        assert_eq!(self.len, old_len, "Store::cuda_append past end");
        let new_len = old_len + add;
        self.reserve_total(new_len);
        let cap = self.cap().max(new_len).max(1);
        if let Some(c) = &mut self.dev {
            if c.buf.bytes() < new_len * 4 {
                let next = g.buf(cap * 4);
                let keep = c.gpu_clean.min(old_len);
                g.copy_d2d(next.ptr(), c.buf.ptr(), keep * 4);
                c.buf = next;
                c.gpu_clean = keep;
            }
        } else {
            self.dev = Some(CudaStore {
                gpu: g.clone(),
                buf: g.buf(cap * 4),
                gpu_clean: 0,
                ram_dirty: AtomicUsize::new(usize::MAX),
                sync: Mutex::new(()),
            });
        }
        let c = self.dev.as_mut().unwrap();
        let p = c.buf.ptr();
        if c.gpu_clean < old_len {
            let host = match self.buf.get_mut() {
                Some(b) => unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f32>(), old_len) },
                None => &[],
            };
            g.put(p + 4 * c.gpu_clean as u64, &host[c.gpu_clean..old_len]);
        }
        c.gpu_clean = new_len;
        let d = c.ram_dirty.get_mut();
        *d = (*d).min(old_len);
        self.len = new_len;
        p
    }

    /// After a kernel changed this store's CUDA copy (from `cuda`): the
    /// values back into RAM, leaving both copies the same.
    #[cfg(feature = "cuda")]
    pub fn from_cuda(&mut self, g: &crate::cuda::Cuda) {
        let len = self.len;
        let p = self.dev.as_ref().expect("CUDA copy").buf.ptr();
        let v = g.read(p, len);
        self.raw_mut().copy_from_slice(&v);
        *self.dev.as_mut().unwrap().ram_dirty.get_mut() = usize::MAX;
    }

    fn raw_mut(&mut self) -> &mut [f32] {
        let len = self.len;
        match self.buf.get_mut() {
            Some(b) => unsafe {
                std::slice::from_raw_parts_mut(b.as_mut_slice().as_mut_ptr().cast(), len)
            },
            None => &mut [],
        }
    }

    /// This store's memory as a Metal buffer.
    #[cfg(target_os = "macos")]
    pub fn gpu(&mut self, g: &crate::metal::Gpu) -> crate::metal::Wrapped {
        if self.buf.get_mut().is_none() {
            self.reserve_total(1);
        }
        if self.gpu.is_none() {
            self.gpu = Some((g.wrap_bytes(self.bytes()), g.reclaim()));
        }
        self.gpu.as_ref().unwrap().0.clone()
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.retire();
    }
}

impl Deref for Store {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        #[cfg(feature = "cuda")]
        self.sync_host();
        // SAFETY: `sync_host` completed any GPU -> RAM copy before returning,
        // and `AlignedBuf` memory is page-aligned, so the cast is aligned.
        match unsafe { (*self.buf.get()).as_ref() } {
            Some(b) => unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), self.len) },
            None => &[],
        }
    }
}

impl DerefMut for Store {
    fn deref_mut(&mut self) -> &mut [f32] {
        #[cfg(feature = "cuda")]
        self.sync_host();
        self.stale(0);
        self.raw_mut()
    }
}

impl Clone for Store {
    fn clone(&self) -> Self {
        Self::from_slice(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grows_and_keeps_values() {
        let mut s = Store::zeros(3);
        assert!(!s.is_empty());
        s[1] = 2.0;
        s.extend_from_slice(&vec![7.0; 5000]);
        assert_eq!(s.len(), 5003);
        assert_eq!(&s[..3], &[0.0, 2.0, 0.0]);
        s.truncate(2);
        s.resize(4);
        assert_eq!(&s[..], &[0.0, 2.0, 0.0, 0.0]);
        assert_eq!(&s.clone()[..], &s[..]);
    }
}
