//! A counting global allocator for tests and fuzz harnesses.
//!
//! Install it in a test binary:
//!
//! ```ignore
//! #[global_allocator]
//! static A: count_alloc::Counting = count_alloc::Counting;
//! ```
//!
//! then [`measure`] counts the bytes the current thread allocates inside a closure: every
//! `alloc` and `alloc_zeroed` by its size, every growing `realloc` by the growth. Frees are
//! not subtracted, so the count is the total requested, an upper bound on the peak. Counts are
//! per thread, so parallel tests don't see each other's allocations.
//!
//! Every test-build oracle (work a test build adds to check the shipped path, and no shipped build
//! does: a second way to the same result, a clone kept to compare against, a check that allocates)
//! runs inside [`uncounted`] wherever a measured call can reach it: built, checked and dropped
//! there. A bound row measures the shipped path; an oracle's allocations in its count would hide
//! a shipped regression under the bound's slack, or fake one when the oracle changes. A crate that
//! has oracles can tell at the start of each oracle body whether it runs inside [`uncounted`]
//! ([`in_uncounted`]) and count the ones that do not, for a row that wants none.
#![deny(missing_docs)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
    // net bytes (allocated minus freed) while `measure_net` runs
    static NET: Cell<i64> = const { Cell::new(0) };
    // allocation calls (`alloc`, `alloc_zeroed`; reallocs not counted) while `measure_calls` runs
    static CALLS: Cell<u64> = const { Cell::new(0) };
    // the most `NET` reached meanwhile (`measure_peak`)
    static NET_PEAK: Cell<i64> = const { Cell::new(0) };
    // allocations (an alloc, an alloc_zeroed, a growing realloc) and frees meanwhile (`measure_counts`)
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
    static FREES: Cell<u64> = const { Cell::new(0) };
    // allocator calls (`alloc`, `alloc_zeroed`, every `realloc`) while `measure_allocator_calls` runs
    static ALLOCATOR_CALLS: Cell<u64> = const { Cell::new(0) };
    static CAPTURE: Cell<bool> = const { Cell::new(false) };
    static SITES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    // how many `uncounted` calls this thread is inside now (`in_uncounted`)
    static UNCOUNTED: Cell<u32> = const { Cell::new(0) };
}

fn call() {
    let _ = ON.try_with(|on| {
        if on.get() {
            let _ = CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
        }
    });
}

/// Measurement: each counted allocator call's backtrace while `capture` is on.
pub fn capture(on: bool) {
    CAPTURE.with(|c| c.set(on));
}

/// The backtraces captured.
pub fn take_sites() -> Vec<String> {
    SITES.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

fn note_site() {
    let _ = CAPTURE.try_with(|c| {
        if c.get() {
            c.set(false);
            let bt = std::backtrace::Backtrace::force_capture().to_string();
            let _ = SITES.try_with(|s| s.borrow_mut().push(bt));
            c.set(true);
        }
    });
}

fn counted(alloc: bool) {
    let _ = ON.try_with(|on| {
        if on.get() {
            let c = if alloc { &ALLOCS } else { &FREES };
            let _ = c.try_with(|n| n.set(n.get().saturating_add(1)));
        }
    });
}

fn net(delta: i64) {
    let _ = ON.try_with(|on| {
        if on.get() {
            let _ = NET.try_with(|n| {
                let v = n.get().saturating_add(delta);
                n.set(v);
                let _ = NET_PEAK.try_with(|p| p.set(p.get().max(v)));
            });
        }
    });
}

fn note(bytes: usize) {
    let _ = ON.try_with(|on| {
        if on.get() {
            let _ = BYTES.try_with(|b| b.set(b.get().saturating_add(bytes)));
            let _ = ALLOCATOR_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
            note_site();
        }
    });
}

/// The allocator: `System`, plus a per-thread byte count while [`measure`] runs.
pub struct Counting;

// SAFETY: every method forwards to `System` with the caller's arguments unchanged; the only
// addition is a thread-local counter update that neither allocates nor unwinds (`const`
// thread-locals with no destructor, accessed through `try_with`).
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        call();
        net(layout.size() as i64);
        counted(true);
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        call();
        net(layout.size() as i64);
        counted(true);
        System.alloc_zeroed(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        net(-(layout.size() as i64));
        counted(false);
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size.saturating_sub(layout.size()));
        net(new_size as i64 - layout.size() as i64);
        if new_size > layout.size() {
            counted(true);
        }
        System.realloc(ptr, layout, new_size)
    }
}

/// Run `f` and return its result with the bytes this thread allocated meanwhile (only
/// meaningful when [`Counting`] is the global allocator; otherwise 0). Not reentrant.
pub fn measure<R>(f: impl FnOnce() -> R) -> (R, usize) {
    BYTES.with(|b| b.set(0));
    ON.with(|on| on.set(true));
    let r = f();
    ON.with(|on| on.set(false));
    (r, BYTES.with(|b| b.get()))
}

/// Run `f` with this thread's counts paused, then put them back as they were: nothing `f`
/// allocates, reallocates or frees is seen by a [`measure`], [`measure_allocator_calls`],
/// [`measure_net`], [`measure_calls`], [`measure_peak`] or [`measure_counts`] around it. For a test
/// build's own checking work (an oracle no shipped build runs) inside a measured call; whatever `f`
/// allocates should be freed inside `f` too, or a later counted free nets it out. The process-wide
/// tallies ([`Peak`], `live`) are not paused. Every test-build oracle a measured call can reach
/// runs in here (the crate docs). Nests; the counts come back as they were even if `f` unwinds.
pub fn uncounted<R>(f: impl FnOnce() -> R) -> R {
    /// Puts the counts back and leaves the depth when `uncounted` returns or unwinds.
    struct Resume(bool);
    impl Drop for Resume {
        fn drop(&mut self) {
            let _ = UNCOUNTED.try_with(|d| d.set(d.get().saturating_sub(1)));
            let _ = ON.try_with(|on| on.set(self.0));
        }
    }
    UNCOUNTED.with(|d| d.set(d.get().saturating_add(1)));
    let _resume = Resume(ON.with(|on| on.replace(false)));
    f()
}

/// Whether this thread runs inside [`uncounted`] now: what an oracle body checks at its start, so
/// a test build can count the oracles that run where a measure would see them.
pub fn in_uncounted() -> bool {
    UNCOUNTED.with(|d| d.get() > 0)
}

/// Run `f` and return its result with the allocator calls this thread made meanwhile (`alloc`,
/// `alloc_zeroed`, and every `realloc`, growing or not; frees not counted). Only meaningful when
/// [`Counting`] is the global allocator; otherwise 0. Not reentrant, and not to be nested with
/// [`measure`] or [`measure_net`].
pub fn measure_allocator_calls<R>(f: impl FnOnce() -> R) -> (R, u64) {
    ALLOCATOR_CALLS.with(|c| c.set(0));
    ON.with(|on| on.set(true));
    let r = f();
    ON.with(|on| on.set(false));
    (r, ALLOCATOR_CALLS.with(|c| c.get()))
}

/// Run `f` and return its result with the bytes this thread allocated and did not free
/// meanwhile: what `f`'s result (and anything else `f` left behind) holds, temporaries
/// excluded. Only meaningful when [`Counting`] is the global allocator; otherwise 0. Frees of
/// memory allocated before the call count too (as negative), so measure a closure that builds
/// something new. Not reentrant, and not to be nested with [`measure`].
pub fn measure_net<R>(f: impl FnOnce() -> R) -> (R, i64) {
    NET.with(|n| n.set(0));
    ON.with(|on| on.set(true));
    let r = f();
    ON.with(|on| on.set(false));
    (r, NET.with(|n| n.get()))
}

/// [`measure_calls`]' result: `f`'s result, the bytes allocated and the allocation calls.
pub type Counted<R> = (R, usize, u64);

/// Run `f` and return its result with the bytes this thread allocated meanwhile (as [`measure`])
/// and its allocation calls (`alloc` and `alloc_zeroed`; a `realloc` is not counted). Only
/// meaningful when [`Counting`] is the global allocator; otherwise 0. Not reentrant.
pub fn measure_calls<R>(f: impl FnOnce() -> R) -> Counted<R> {
    BYTES.with(|b| b.set(0));
    CALLS.with(|c| c.set(0));
    ON.with(|on| on.set(true));
    let r = f();
    ON.with(|on| on.set(false));
    (r, BYTES.with(|b| b.get()), CALLS.with(|c| c.get()))
}

/// Run `f` and return its result with this thread's net bytes when it returns (what its result
/// and anything it left behind hold) and the most its net bytes reached meanwhile: a peak over
/// the bytes live when it started (e.g. a load's peak above its steady state).
/// Only meaningful when [`Counting`] is the global allocator; otherwise 0, 0. Not reentrant, and
/// not to be nested with [`measure`] or [`measure_net`].
pub fn measure_peak<R>(f: impl FnOnce() -> R) -> (R, i64, i64) {
    NET.with(|n| n.set(0));
    NET_PEAK.with(|p| p.set(0));
    ON.with(|on| on.set(true));
    let r = f();
    ON.with(|on| on.set(false));
    (r, NET.with(|n| n.get()), NET_PEAK.with(|p| p.get()))
}

/// Run `f` and return its result with the allocations this thread made meanwhile (an `alloc`, an
/// `alloc_zeroed` and a growing `realloc` count one each) and the frees (e.g. a
/// load's allocation count; what it frees before returning is its transient allocations when it
/// builds something new). Only meaningful when [`Counting`] is the global allocator; otherwise 0, 0.
/// Not reentrant, and not to be nested with the other measures.
pub fn measure_counts<R>(f: impl FnOnce() -> R) -> (R, u64, u64) {
    ALLOCS.with(|n| n.set(0));
    FREES.with(|n| n.set(0));
    ON.with(|on| on.set(true));
    let r = f();
    ON.with(|on| on.set(false));
    (r, ALLOCS.with(|n| n.get()), FREES.with(|n| n.get()))
}

/// While [`measure_counts`] runs (from inside it): this thread's allocations and frees so far, for
/// a split of one measure by phase. Not reset.
pub fn counts_now() -> (u64, u64) {
    (ALLOCS.with(|n| n.get()), FREES.with(|n| n.get()))
}

static PEAK_LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK_TOP: AtomicI64 = AtomicI64::new(0);

/// A second allocator, for a peak: every thread's live bytes and the most they reached. A growing
/// `realloc` counts old and new together (it may need both), a shrinking one neither.
pub struct Peak;

fn peak_up(n: usize) {
    let live = PEAK_LIVE
        .fetch_add(n as i64, Ordering::Relaxed)
        .saturating_add(n as i64);
    PEAK_TOP.fetch_max(live, Ordering::Relaxed);
}

// SAFETY: every call goes to `System` with the caller's arguments; the counters don't touch memory.
unsafe impl GlobalAlloc for Peak {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        peak_up(layout.size());
        // SAFETY: as the caller promises.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        peak_up(layout.size());
        // SAFETY: as the caller promises.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        PEAK_LIVE.fetch_sub(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: as the caller promises.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() {
            peak_up(new_size);
        } else {
            PEAK_LIVE.fetch_add(new_size as i64, Ordering::Relaxed);
        }
        PEAK_LIVE.fetch_sub(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: as the caller promises.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// With [`Peak`] installed: the live bytes now, and the top starts again from them.
pub fn peak_reset() -> i64 {
    let live = PEAK_LIVE.load(Ordering::Relaxed);
    PEAK_TOP.store(live, Ordering::Relaxed);
    live
}

/// With [`Peak`] installed: the live bytes now.
pub fn peak_live() -> i64 {
    PEAK_LIVE.load(Ordering::Relaxed)
}

/// With [`Peak`] installed: the most live bytes since the last [`peak_reset`].
pub fn peak_top() -> i64 {
    PEAK_TOP.load(Ordering::Relaxed)
}

static PEAK_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    // whether this thread holds `PEAK_SERIAL` (through a `PeakSerial`)
    static PEAK_HELD: Cell<bool> = const { Cell::new(false) };
}

/// With [`Peak`] installed: THE one lock for every test row that reads the counter. [`Peak`]
/// counts every thread's bytes, so rows measuring at once (a parallel test runner) count each
/// other's; a row holds this for its whole run, and checks [`peak_serial_held`] before each read.
/// Poison-tolerant: a row that panicked does not stop the rows after it.
pub fn peak_serial() -> PeakSerial {
    let guard = PEAK_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    PEAK_HELD.with(|h| h.set(true));
    PeakSerial { _guard: guard }
}

/// [`peak_serial`]'s lock, held until dropped (bind it to a named variable, not `_`).
#[must_use = "the lock is released when this is dropped"]
pub struct PeakSerial {
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl Drop for PeakSerial {
    fn drop(&mut self) {
        let _ = PEAK_HELD.try_with(|h| h.set(false));
    }
}

/// Whether this thread holds [`peak_serial`]'s lock: a row's premise before it reads [`Peak`]'s
/// counter.
pub fn peak_serial_held() -> bool {
    PEAK_HELD.with(|h| h.get())
}

static TALLY_ON: AtomicBool = AtomicBool::new(false);
static TALLY_N: AtomicU64 = AtomicU64::new(0);
static TALLY_BYTES: AtomicU64 = AtomicU64::new(0);

static LIVE_ON: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicI64 = AtomicI64::new(0);
static LIVE_PEAK: AtomicI64 = AtomicI64::new(0);

/// [`Tally`]'s live bytes while [`live_on`] is set: every thread's allocations less its frees
/// since [`live_reset`], and the most that reached (a growing `realloc` counts its growth, a
/// shrinking one gives back its shrink). Frees of memory allocated before count too.
fn live_add(n: i64) {
    if LIVE_ON.load(Ordering::Relaxed) {
        let v = LIVE.fetch_add(n, Ordering::Relaxed) + n;
        LIVE_PEAK.fetch_max(v, Ordering::Relaxed);
    }
}

/// With [`Tally`] installed: start (`true`) or stop following live bytes.
pub fn live_on(on: bool) {
    LIVE_ON.store(on, Ordering::Relaxed);
}

/// With [`Tally`] installed: live bytes and their peak back to 0.
pub fn live_reset() {
    LIVE.store(0, Ordering::Relaxed);
    LIVE_PEAK.store(0, Ordering::Relaxed);
}

/// With [`Tally`] installed: (live bytes, their peak) since [`live_reset`].
pub fn live() -> (i64, i64) {
    (
        LIVE.load(Ordering::Relaxed),
        LIVE_PEAK.load(Ordering::Relaxed),
    )
}

/// A third allocator, for counts: every thread's allocations and bytes requested while
/// [`tally_on`] is set (one relaxed load per call while it isn't). An `alloc`, an `alloc_zeroed`
/// and a growing `realloc` count one allocation each, by the bytes requested (a `realloc` by its
/// growth). Frees are not counted.
pub struct Tally;

fn tally_up(n: usize) {
    if TALLY_ON.load(Ordering::Relaxed) {
        TALLY_N.fetch_add(1, Ordering::Relaxed);
        TALLY_BYTES.fetch_add(n as u64, Ordering::Relaxed);
    }
}

// SAFETY: every call goes to `System` with the caller's arguments; the counters don't touch memory.
unsafe impl GlobalAlloc for Tally {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        tally_up(layout.size());
        live_add(layout.size() as i64);
        // SAFETY: as the caller promises.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        tally_up(layout.size());
        live_add(layout.size() as i64);
        // SAFETY: as the caller promises.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        live_add(-(layout.size() as i64));
        // SAFETY: as the caller promises.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() {
            tally_up(new_size - layout.size());
        }
        live_add(new_size as i64 - layout.size() as i64);
        // SAFETY: as the caller promises.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// With [`Tally`] installed: start (`true`) or stop counting.
pub fn tally_on(on: bool) {
    TALLY_ON.store(on, Ordering::Relaxed);
}

/// With [`Tally`] installed: the allocations and bytes requested counted so far.
pub fn tally() -> (u64, u64) {
    (
        TALLY_N.load(Ordering::Relaxed),
        TALLY_BYTES.load(Ordering::Relaxed),
    )
}

/// With feature `bench-alloc-sites` (allocation-site counting for the crate's tests; off by
/// default): [`Counting`] plus a recorder of call stacks, so a test can name where its bytes
/// are allocated. Install [`sites::Sites`] as the global allocator, call [`sites::start`]
/// around the work, then [`sites::stop`] for the recorded (bytes, call stack) pairs on this
/// thread.
#[cfg(feature = "bench-alloc-sites")]
pub mod sites {
    use std::alloc::{GlobalAlloc, Layout};
    use std::backtrace::Backtrace;
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::Counting;

    static ON: AtomicBool = AtomicBool::new(false);
    static MIN: AtomicUsize = AtomicUsize::new(usize::MAX);
    static MAX: AtomicUsize = AtomicUsize::new(0);
    static OVER: AtomicUsize = AtomicUsize::new(0);

    thread_local! {
        static IN_HOOK: Cell<bool> = const { Cell::new(false) };
        static RECORDED: RefCell<Vec<(usize, Backtrace)>> = const { RefCell::new(Vec::new()) };
    }

    /// [`Counting`], recording the call stack of every allocation (or growth) of at least the
    /// `min` bytes [`start`] set, on the thread that started it, while recording is on.
    pub struct Sites;

    /// Record `bytes` with its call stack: the first `max` with a stack, the rest summed.
    fn record(bytes: usize) {
        if !ON.load(Ordering::Relaxed) || bytes < MIN.load(Ordering::Relaxed) {
            return;
        }
        // the recorder's own allocations pass through unrecorded
        if IN_HOOK.try_with(|c| c.replace(true)).unwrap_or(true) {
            return;
        }
        let max = MAX.load(Ordering::Relaxed);
        let full = RECORDED
            .try_with(|r| r.borrow().len() >= max)
            .unwrap_or(true);
        if full {
            OVER.fetch_add(bytes, Ordering::Relaxed);
        } else {
            let bt = Backtrace::force_capture();
            let _ = RECORDED.try_with(|r| r.borrow_mut().push((bytes, bt)));
        }
        let _ = IN_HOOK.try_with(|c| c.set(false));
    }

    // SAFETY: every method forwards to `Counting` (itself `System`) with the caller's arguments
    // unchanged. The recorder runs first; its own allocations go through with the hook flag set,
    // so it never re-enters, and it never touches the memory being allocated.
    unsafe impl GlobalAlloc for Sites {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record(layout.size());
            // SAFETY: as the caller promises.
            unsafe { Counting.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record(layout.size());
            // SAFETY: as the caller promises.
            unsafe { Counting.alloc_zeroed(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: as the caller promises.
            unsafe { Counting.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            record(new_size.saturating_sub(layout.size()));
            // SAFETY: as the caller promises.
            unsafe { Counting.realloc(ptr, layout, new_size) }
        }
    }

    /// Start recording on this thread: allocations (or growths) of at least `min` bytes, the
    /// first `max` with their call stacks.
    pub fn start(min: usize, max: usize) {
        let _ = RECORDED.try_with(|r| r.borrow_mut().clear());
        OVER.store(0, Ordering::Relaxed);
        MIN.store(min, Ordering::Relaxed);
        MAX.store(max, Ordering::Relaxed);
        ON.store(true, Ordering::Relaxed);
    }

    /// Stop recording: the recorded (bytes, call stack) pairs, and the bytes recorded past `max`
    /// without a stack.
    pub fn stop() -> (Vec<(usize, Backtrace)>, usize) {
        ON.store(false, Ordering::Relaxed);
        let rec = RECORDED
            .try_with(|r| std::mem::take(&mut *r.borrow_mut()))
            .unwrap_or_default();
        (rec, OVER.swap(0, Ordering::Relaxed))
    }
}
