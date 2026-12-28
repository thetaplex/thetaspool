//! A small team of threads that spins briefly between jobs, then sleeps.
//!
//! A reply token is hundreds of tiny fork-joins. Rayon workers fall asleep
//! between them, and waking them costs more than the work. CPU passes of one
//! token run on this team instead, and so do the experts that a reply on CUDA
//! computes on the CPU; everything else stays on rayon. A thread uses the team
//! only while it holds the guard from [`enter`], so Metal and Vulkan, which
//! never take it, never start these threads.
//!
//! A guard may ask for fewer threads ([`enter_sized`]). The workers past that
//! size are benched: parked, not spinning, and given no work until a job of a
//! larger size calls them back.
//!
//! A job's indices go to its threads in contiguous shares, and a thread that
//! runs out takes the back half of the largest share left. Neighbouring
//! indices are then usually neighbouring memory, which the hardware prefetcher
//! can follow, and a slow or late thread still gives its work away.
//!
//! One job at a time. `gate` packs an epoch, an OPEN bit and the number of
//! workers inside. The caller writes the job while the gate is closed and empty,
//! then opens it under a new epoch. A worker joins only an open gate, so the
//! caller never waits for a sleeping worker, only for those already inside.

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};
use std::time::{Duration, Instant};

/// Low bits of `gate`: workers inside.
const COUNT: u64 = 0xFFFF;
/// `gate` accepts workers.
const OPEN: u64 = 1 << 16;
/// The epoch is `gate >> EPOCH_SHIFT` (47 bits: it does not wrap).
const EPOCH_SHIFT: u32 = 17;
/// How long an idle worker spins before it sleeps.
const SPIN: Duration = Duration::from_micros(200);

type Payload = Box<dyn Any + Send>;

/// A thread's unclaimed indices `lo..hi` as [`pack`] holds them, on a cache
/// line of its own. Only its thread takes from the front; others cut the back.
#[repr(align(128))]
struct Share(AtomicU64);

/// `lo..hi`; `u32` halves, so a job has at most `u32::MAX` indices.
fn pack(lo: u64, hi: u64) -> u64 {
    hi << 32 | lo
}

fn unpack(range: u64) -> (u64, u64) {
    (range & 0xFFFF_FFFF, range >> 32)
}

#[derive(Clone, Copy)]
struct Job {
    /// The caller's closure with its lifetime erased; see [`Shared::run`].
    f: *const (dyn Fn(usize) + Sync),
}

struct Shared {
    gate: AtomicU64,
    job: UnsafeCell<Job>,
    /// The job's unclaimed indices: the caller's share, then each worker's.
    shares: Box<[Share]>,
    /// Held by the one caller whose job the team is running.
    caller: Mutex<()>,
    /// The first panic of a worker in the job.
    panic: Mutex<Option<Payload>>,
    sleepers: AtomicUsize,
    park: Mutex<()>,
    wake: Condvar,
    /// Workers numbered below this may join a job; written by the holder of
    /// `caller` while the gate is closed.
    limit: AtomicUsize,
    /// Where the other workers wait, so that jobs do not wake them.
    bench: Condvar,
}

// SAFETY: every field but `job` is `Sync` by itself. `job` is written only by
// the holder of `caller` while the gate is closed with no worker inside, and
// read only by that caller and by workers inside the gate; the orderings on
// `gate` put each write before the reads that follow it and after those that
// preceded it. The closure behind the pointer is `Sync`.
unsafe impl Sync for Shared {}
// SAFETY: the raw closure pointer is only dereferenced as described above.
unsafe impl Send for Shared {}

struct Team {
    shared: &'static Shared,
    workers: usize,
}

thread_local! {
    static ENTERED: Cell<bool> = const { Cell::new(false) };
    static IN_JOB: Cell<bool> = const { Cell::new(false) };
    /// Threads, with the caller, that the guard's jobs may use.
    static SIZE: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// A lock that a panic elsewhere must not disable: none of these guard data
/// that a panic can leave half-written.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn team() -> &'static Team {
    static TEAM: OnceLock<Team> = OnceLock::new();
    TEAM.get_or_init(|| {
        let nothing: &'static (dyn Fn(usize) + Sync) = &|_| {};
        // The caller works too.
        let want = (rayon::current_num_threads().saturating_sub(1)).min(COUNT as usize);
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            gate: AtomicU64::new(0),
            job: UnsafeCell::new(Job { f: nothing }),
            shares: (0..=want).map(|_| Share(AtomicU64::new(0))).collect(),
            caller: Mutex::new(()),
            panic: Mutex::new(None),
            sleepers: AtomicUsize::new(0),
            park: Mutex::new(()),
            wake: Condvar::new(),
            limit: AtomicUsize::new(usize::MAX),
            bench: Condvar::new(),
        }));
        let workers = (0..want)
            .filter(|&i| {
                std::thread::Builder::new()
                    .name(format!("ts-team-{i}"))
                    .spawn(move || shared.work(i))
                    .is_ok()
            })
            .count();
        Team { shared, workers }
    })
}

/// Lets the current thread use the team until dropped.
#[must_use]
pub struct Guard {
    prev: (bool, usize),
    /// The flag is thread-local, so the guard must stay on its thread.
    _not_send: PhantomData<*const ()>,
}

/// Threads a reply may use, the caller included; all of the pool until set.
static REPLY: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Keep the team to `n` threads while the rayon pool, which reads prompts, may
/// be larger (ADR 49).
pub fn set_reply(n: usize) {
    REPLY.store(n.max(1), Ordering::Relaxed);
}

/// Threads of a reply.
pub fn reply_threads() -> usize {
    REPLY
        .load(Ordering::Relaxed)
        .min(rayon::current_num_threads())
}

/// Threads that parallel work from this thread runs on: cut work for this many.
pub fn threads() -> usize {
    if engaged() {
        SIZE.get().min(reply_threads())
    } else {
        rayon::current_num_threads()
    }
}

pub fn enter() -> Guard {
    enter_sized(usize::MAX)
}

/// [`enter`], using at most `size` threads, the current one included.
pub fn enter_sized(size: usize) -> Guard {
    Guard {
        prev: (
            ENTERED.replace(true),
            SIZE.replace(size.min(REPLY.load(Ordering::Relaxed))),
        ),
        _not_send: PhantomData,
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        ENTERED.set(self.prev.0);
        SIZE.set(self.prev.1);
    }
}

/// Marks the current thread as running a job's indices until dropped.
struct InJob(bool);

impl InJob {
    fn set() -> Self {
        Self(IN_JOB.replace(true))
    }
}

impl Drop for InJob {
    fn drop(&mut self) {
        IN_JOB.set(self.0);
    }
}

/// Whether [`for_each`] from this thread would use the team.
pub fn active() -> bool {
    // In this order: a thread without a guard never starts the team.
    ENTERED.get() && !IN_JOB.get() && team().workers > 0
}

/// Whether parallel work from this thread belongs to the team rather than to
/// rayon: it is [`active`], or already inside a job, where [`for_each`] runs
/// inline.
pub fn engaged() -> bool {
    IN_JOB.get() || active()
}

/// Run `f(0..n)` on the team and this thread; return when every call is done.
/// Nested calls, and calls while another thread's job runs, run inline.
pub fn for_each(n: usize, f: &(dyn Fn(usize) + Sync)) {
    // One index runs inline, unmarked, so that work inside it can still spread.
    if n <= 1 || n > u32::MAX as usize || IN_JOB.get() {
        return (0..n).for_each(f);
    }
    let team = team();
    let s = team.shared;
    let _caller = match s.caller.try_lock() {
        Ok(g) if team.workers > 0 => g,
        // A job that panicked on its caller poisons the lock; it guards no data.
        Err(TryLockError::Poisoned(p)) if team.workers > 0 => p.into_inner(),
        _ => {
            let _in = InJob::set();
            return (0..n).for_each(f);
        }
    };
    let limit = SIZE.get().saturating_sub(1).min(team.workers);
    // Relaxed: only holders of `caller` write it.
    if s.limit.load(Ordering::Relaxed) != limit {
        // SeqCst, then the lock: a benched worker either sees the new limit
        // or is waiting when notified.
        s.limit.store(limit, Ordering::SeqCst);
        let _park = lock(&s.park);
        s.bench.notify_all();
    }
    if limit == 0 {
        let _in = InJob::set();
        return (0..n).for_each(f);
    }
    // SAFETY: only the lifetime changes. `close` below, run also on unwind,
    // returns only once no worker can call `f` again, so `f` is live for every
    // use of the pointer.
    let f: *const (dyn Fn(usize) + Sync) = unsafe {
        std::mem::transmute::<
            *const (dyn Fn(usize) + Sync + '_),
            *const (dyn Fn(usize) + Sync + 'static),
        >(f)
    };
    // SAFETY: we hold `caller`, and the last job left the gate closed with no
    // worker inside (its `close` saw their departure with Acquire), so nothing
    // else touches `job` now.
    unsafe { *s.job.get() = Job { f } };
    // Relaxed: published to workers by the gate store below.
    let (n, threads) = (n as u64, limit as u64 + 1);
    for (i, share) in s.shares.iter().enumerate() {
        let i = (i as u64).min(threads);
        let next = (i + 1).min(threads);
        let range = pack(n * i / threads, n * next / threads);
        share.0.store(range, Ordering::Relaxed);
    }
    // Relaxed: the last writes of `gate` happen before this through `close`
    // and the `caller` lock.
    let epoch = (s.gate.load(Ordering::Relaxed) >> EPOCH_SHIFT) + 1;
    // SeqCst: releases `job` and `next` to joining workers, and is ordered
    // against the `sleepers` load below (see `Shared::wait`).
    s.gate.store(epoch << EPOCH_SHIFT | OPEN, Ordering::SeqCst);
    if s.sleepers.load(Ordering::SeqCst) > 0 {
        // Taking the lock means a worker that announced sleep is now waiting.
        let _park = lock(&s.park);
        s.wake.notify_all();
    }
    struct Close(&'static Shared);
    impl Drop for Close {
        fn drop(&mut self) {
            // Unwinding from the caller's own panic: a worker's is discarded.
            drop(self.0.close());
        }
    }
    let close = Close(s);
    {
        let _in = InJob::set();
        // SAFETY: the job is published and we are its caller.
        unsafe { s.run(0) };
    }
    std::mem::forget(close);
    let panic = s.close();
    // The last worker has left: an index still in a share never ran.
    debug_assert!(
        panic.is_some()
            || s.shares.iter().all(|share| {
                let (lo, hi) = unpack(share.0.load(Ordering::Relaxed));
                lo >= hi
            }),
        "a job of {n} left indices unrun"
    );
    if let Some(p) = panic {
        resume_unwind(p);
    }
}

impl Shared {
    /// As thread `me` (0: the caller), claim and run indices of the job until
    /// none are left.
    ///
    /// # Safety
    /// The caller of the current job, or a worker inside the gate: then `job`
    /// is not being written and its closure is alive.
    unsafe fn run(&self, me: usize) {
        // SAFETY: by this function's contract.
        let Job { f } = unsafe { *self.job.get() };
        // SAFETY: likewise; the caller keeps the closure alive until it has
        // closed the gate and every worker has left.
        let f = unsafe { &*f };
        let own = &self.shares[me].0;
        loop {
            // Relaxed here and in `steal`: only that each index is claimed
            // once matters, which the read-modify-writes of one atomic give.
            let mut range = own.load(Ordering::Relaxed);
            loop {
                let (lo, hi) = unpack(range);
                if lo >= hi {
                    break;
                }
                let next = pack(lo + 1, hi);
                match own.compare_exchange_weak(range, next, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        f(lo as usize);
                        range = own.load(Ordering::Relaxed);
                    }
                    Err(now) => range = now,
                }
            }
            if !self.steal(own) {
                break;
            }
        }
    }

    /// Move the back half of the largest share to the empty share `own`:
    /// false when every share is empty.
    fn steal(&self, own: &AtomicU64) -> bool {
        loop {
            let left = |&(_, range): &(&Share, u64)| {
                let (lo, hi) = unpack(range);
                hi.saturating_sub(lo)
            };
            // Each share is loaded once, so "empty" below is what was seen.
            let seen = self.shares.iter().map(|s| (s, s.0.load(Ordering::Relaxed)));
            let Some(largest) = seen.max_by_key(left) else {
                return false;
            };
            if left(&largest) == 0 {
                return false;
            }
            let (from, range) = largest;
            let (lo, hi) = unpack(range);
            let mid = lo + (hi - lo) / 2;
            let kept = pack(lo, mid);
            if from
                .0
                .compare_exchange(range, kept, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                // Nobody else writes an empty share.
                own.store(pack(mid, hi), Ordering::Relaxed);
                return true;
            }
        }
    }

    /// Stop admitting workers, wait for those inside, and take their panic.
    fn close(&self) -> Option<Payload> {
        // Relaxed: joins and this are read-modify-writes of one atomic, so each
        // join is either before it (and counted) or fails.
        self.gate.fetch_and(!OPEN, Ordering::Relaxed);
        let mut spins = 0u32;
        // Acquire, pairing with each worker's Release on leaving: all its
        // writes, and its last use of the job, happen before we return.
        while self.gate.load(Ordering::Acquire) & COUNT != 0 {
            if spins < 1024 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        lock(&self.panic).take()
    }

    /// Worker number `me`.
    fn work(&self, me: usize) {
        IN_JOB.set(true);
        let mut served = 0;
        loop {
            let g = self.wait(me, served);
            // Acquire, pairing with the Release publish: `job` and `next` of
            // this epoch are visible. It fails if the gate moved at all.
            if self
                .gate
                .compare_exchange(g, g + 1, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                continue;
            }
            served = g >> EPOCH_SHIFT;
            // Inside the gate `limit` is this job's: it was written before
            // the publish that the join above acquired.
            if me < self.limit.load(Ordering::Relaxed) {
                // SAFETY: we are inside the gate until the decrement below.
                if let Err(p) = catch_unwind(AssertUnwindSafe(|| unsafe { self.run(me + 1) })) {
                    lock(&self.panic).get_or_insert(p);
                }
            }
            // Release: see `close`.
            self.gate.fetch_sub(1, Ordering::Release);
        }
    }

    /// The gate value of an open job other than epoch `served`: spin for a
    /// while, then sleep. Worker `me` waits on the bench while past `limit`.
    fn wait(&self, me: usize, served: u64) -> u64 {
        let new = |g: u64| g & OPEN != 0 && g >> EPOCH_SHIFT != served;
        let benched = || me >= self.limit.load(Ordering::SeqCst);
        loop {
            if benched() {
                let mut park = lock(&self.park);
                while benched() {
                    park = self
                        .bench
                        .wait(park)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
            let start = Instant::now();
            let mut spins = 0u32;
            loop {
                // Relaxed: only a hint; the joining CAS synchronises.
                let g = self.gate.load(Ordering::Relaxed);
                if new(g) {
                    return g;
                }
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins.is_multiple_of(64) && (benched() || start.elapsed() >= SPIN) {
                    break;
                }
            }
            if benched() {
                continue;
            }
            let park = lock(&self.park);
            // SeqCst on this add and load, and on the caller's store and load:
            // in their single order, either the caller sees a sleeper and
            // notifies, or this load sees its job.
            self.sleepers.fetch_add(1, Ordering::SeqCst);
            if !new(self.gate.load(Ordering::SeqCst)) {
                drop(self.wake.wait(park).unwrap_or_else(PoisonError::into_inner));
            }
            self.sleepers.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// `data.par_chunks_mut(chunk).enumerate().for_each(..)` on the team.
pub fn for_each_chunk_mut<T: Send>(
    data: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    struct Base<T>(*mut T);
    // SAFETY: the pointer is only used to make disjoint `&mut [T]`, which
    // moves `T`s between threads: `T: Send`.
    unsafe impl<T: Send> Sync for Base<T> {}
    impl<T> Base<T> {
        fn get(&self) -> *mut T {
            self.0
        }
    }
    assert!(chunk > 0);
    let len = data.len();
    let base = Base(data.as_mut_ptr());
    for_each(len.div_ceil(chunk), &|i| {
        let start = i * chunk;
        // SAFETY: `for_each` passes each `i < len.div_ceil(chunk)` once, so
        // `start < len` and the parts are disjoint and in bounds. `data` stays
        // mutably borrowed until `for_each` has returned.
        let part = unsafe {
            std::slice::from_raw_parts_mut(base.get().add(start), chunk.min(len - start))
        };
        f(i, part);
    });
}

/// `(0..n).into_par_iter().map(f).collect()` on the team.
pub fn map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for_each_chunk_mut(&mut out, 1, |i, o| o[0] = Some(f(i)));
    out.into_iter()
        .map(|o| o.expect("every index ran"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn on_worker() -> bool {
        std::thread::current()
            .name()
            .is_some_and(|n| n.starts_with("ts-team-"))
    }

    fn check(n: usize) {
        let ran: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        for_each(n, &|i| {
            ran[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(ran.iter().all(|r| r.load(Ordering::Relaxed) == 1), "n={n}");
    }

    /// One thread is stuck on its first index: the others take the rest of
    /// its share.
    #[test]
    fn a_slow_thread_gives_its_share_away() {
        let _team = enter();
        for slow in [0usize, 63] {
            let ran: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
            for_each(64, &|i| {
                if i == slow {
                    std::thread::sleep(Duration::from_millis(5));
                }
                ran[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(ran.iter().all(|r| r.load(Ordering::Relaxed) == 1));
        }
    }

    /// Short jobs while the workers sleep: every share is taken before
    /// `for_each` returns. A thread that left early once lost an index here.
    #[test]
    fn jobs_with_sleeping_workers_run_every_index() {
        let _team = enter();
        for i in 0..3000 {
            std::thread::sleep(Duration::from_micros(if i % 3 == 0 { 300 } else { 0 }));
            check(2 + i % 31);
        }
    }

    #[test]
    fn a_reply_count_above_the_pool_is_the_pool() {
        set_reply(rayon::current_num_threads() + 8);
        assert_eq!(reply_threads(), rayon::current_num_threads());
        let _team = enter();
        assert_eq!(threads(), rayon::current_num_threads());
        check(100);
        let _one = enter_sized(1);
        assert!(threads() == 1 || !engaged());
        check(100);
    }

    #[test]
    fn every_index_runs_once() {
        let _team = enter();
        for n in 0..300 {
            check(n);
        }
        for i in 0..5000 {
            check(2 + i % 31);
        }
    }

    #[test]
    fn parked_workers_wake() {
        let _team = enter();
        for _ in 0..20 {
            std::thread::sleep(Duration::from_millis(2));
            check(64);
        }
    }

    #[test]
    fn concurrent_callers() {
        std::thread::scope(|s| {
            for t in 0..2 {
                s.spawn(move || {
                    let _team = enter();
                    for r in 0..2000 {
                        let got = map(40, |i| i * 7 + t + r);
                        assert!(got.iter().enumerate().all(|(i, &v)| v == i * 7 + t + r));
                    }
                });
            }
        });
    }

    #[test]
    fn nested_call_completes() {
        let _team = enter();
        for _ in 0..200 {
            let sum = AtomicUsize::new(0);
            for_each(8, &|_| {
                assert!(!active() && engaged());
                for_each(16, &|j| {
                    sum.fetch_add(j, Ordering::Relaxed);
                });
            });
            assert_eq!(sum.load(Ordering::Relaxed), 8 * 120);
        }
    }

    #[test]
    fn chunks_cover_the_slice() {
        let _team = enter();
        let mut v = vec![0usize; 1000];
        for_each_chunk_mut(&mut v, 33, |i, c| {
            c.iter_mut()
                .enumerate()
                .for_each(|(j, x)| *x += i * 33 + j + 1)
        });
        assert!(v.iter().enumerate().all(|(i, &x)| x == i + 1));
    }

    #[test]
    fn worker_panic_reaches_the_caller() {
        let _team = enter();
        if !active() {
            return;
        }
        // Retried: the job runs inline while another test holds the team.
        loop {
            let panicked = AtomicBool::new(false);
            let r = catch_unwind(AssertUnwindSafe(|| {
                for_each(2, &|_| {
                    if on_worker() {
                        panicked.store(true, Ordering::Release);
                        panic!("worker boom");
                    }
                    let t = Instant::now();
                    while !panicked.load(Ordering::Acquire) && t.elapsed().as_millis() < 20 {
                        std::thread::yield_now();
                    }
                })
            }));
            if let Err(p) = r {
                assert_eq!(p.downcast_ref::<&str>(), Some(&"worker boom"));
                break;
            }
        }
        check(100);
    }

    #[test]
    fn caller_panic_waits_for_workers() {
        let _team = enter();
        if !active() {
            return;
        }
        let me = std::thread::current().id();
        loop {
            let (entered, left) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let by_caller = AtomicBool::new(false);
            let r = catch_unwind(AssertUnwindSafe(|| {
                for_each(64, &|_| {
                    if std::thread::current().id() == me {
                        let t = Instant::now();
                        while entered.load(Ordering::Acquire) == 0 && t.elapsed().as_millis() < 20 {
                            std::thread::yield_now();
                        }
                        by_caller.store(true, Ordering::Relaxed);
                        panic!("caller boom");
                    }
                    entered.fetch_add(1, Ordering::Release);
                    std::thread::sleep(Duration::from_micros(100));
                    left.fetch_add(1, Ordering::Release);
                })
            }));
            assert_eq!(r.is_err(), by_caller.load(Ordering::Relaxed));
            assert_eq!(
                entered.load(Ordering::Acquire),
                left.load(Ordering::Acquire)
            );
            // Done once a worker was inside when the caller panicked.
            if r.is_err() && left.load(Ordering::Acquire) > 0 {
                break;
            }
        }
        check(100);
    }

    /// The worker number of this thread; none on a caller.
    fn worker() -> Option<usize> {
        let name = std::thread::current().name()?.to_string();
        name.strip_prefix("ts-team-")?.parse().ok()
    }

    /// A job of `n` indices under a guard of `size`: every index runs once, on
    /// the caller or a worker inside the size. Returns whether a worker ran.
    fn sized(size: usize, n: usize, slow: bool) -> bool {
        let _team = enter_sized(size);
        let ran: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        let helped = AtomicBool::new(false);
        for_each(n, &|i| {
            if let Some(w) = worker() {
                assert!(w + 1 < size, "worker {w} in a job of {size}");
                helped.store(true, Ordering::Relaxed);
            }
            if slow {
                std::thread::sleep(Duration::from_micros(50));
            }
            ran[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(ran.iter().all(|r| r.load(Ordering::Relaxed) == 1), "n={n}");
        helped.load(Ordering::Relaxed)
    }

    #[test]
    fn changing_size_neither_hangs_nor_gives_benched_workers_work() {
        let sizes = [1, 2, 8, usize::MAX, 3];
        for i in 0..4000 {
            sized(sizes[i * 7 % sizes.len()], 2 + i % 61, false);
            if i % 500 == 0 {
                // Long enough for the workers to sleep.
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        for i in 0..60 {
            sized(sizes[i % sizes.len()], 64, true);
        }
    }

    #[test]
    fn benched_workers_come_back() {
        let _team = enter();
        if !active() {
            return;
        }
        for _ in 0..50 {
            assert!(!sized(1, 16, false));
            // Retried: the job runs inline while another test holds the team.
            while !sized(2, 16, true) {}
            while !sized(usize::MAX, 64, true) {}
        }
    }

    #[test]
    fn callers_of_different_sizes() {
        std::thread::scope(|s| {
            for size in [2, usize::MAX, 3] {
                s.spawn(move || (0..600).for_each(|i| _ = sized(size, 2 + i % 40, i % 50 == 0)));
            }
        });
    }

    #[test]
    fn guard_scopes_the_team() {
        assert!(!active() && !engaged());
        let outer = enter();
        let has_workers = active();
        {
            let _inner = enter();
            assert_eq!(active(), has_workers);
        }
        assert_eq!(active(), has_workers);
        drop(outer);
        assert!(!active() && !engaged());
    }
}
