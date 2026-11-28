//! An update of n bytes whose base is d changes behind the frontier costs
//!
//! ```text
//! units = k·(n + d)·⌈log₂(M + 2)⌉ + c
//! ```
//!
//! - **n**: the update's size in bytes as it arrived (`DecodedUpdate::wire_bytes`).
//! - **d**: the base distance, counted in changes (runs): the changes in the replica's
//!   frontier closure that are not in the closure of the update's base (the union of its new
//!   runs' parents outside the update), i.e. the concurrent runs the merge must cross. It is
//!   computed exactly by a lamport-ordered walk that stops as soon as every queued item is in
//!   both closures ([`super::causal`]), so its own cost is O((d + boundary) · log).
//! - **M**: the merge-state size. Resident merge state arrives with the text layer;
//!   until then M is the graph's change count, an upper bound of it in this
//!   module's terms.
//! - **k, c**: [`WORK_K`] = 1 and [`WORK_C`] = 64, fixed values. No signature depends on them.
//!
//! **Who pays.** The sender is charged `k·n·⌈log₂(M + 2)⌉ + c`; each crossed
//! run's author is debited `k·⌈log₂(M + 2)⌉` per crossed run, on its own meter. The update's
//! `units` is the sum, so the sender's charge never grows with d.
//!
//! **Two n's.** A check takes n from the update as it arrived: the sender's charge, the walk's bound and
//! the units a token reports. What the store then takes is the record, whose bytes hold the same events
//! with a store frame, the change's apply position and a meta section per run, and n there is the
//! record's. So `Meter::work_units` counts stored bytes, and a sender's budget counts sent bytes.
//!
//! **The walk is metered.** Computing d walks the graph, and without the
//! stability frontier (or for a relay whose base doesn't hold it) that walk can cost more than d:
//! it pops every change between the frontier and the lowest change the base lacks, shared ones
//! included.
//!
//! **Why the factor 2 ([`WALK_FACTOR`], a fixed value).** An honest
//! concurrent update's walk pops each crossed change once, and also the shared changes that
//! interleave with them by lamport (the sender's own recent changes): about 2·d. On a real
//! editing trace with no S, the walk of `k·(n + d)·log + c` refused honest deliveries. The factor
//! makes room for that and no more: a walk past `2·k·(n + d)·⌈log₂(M + 2)⌉ + c` is still refused
//! (tests: `a_walk_past_its_bound_is_refused`). The update's charged `units` stay
//! `k·(n + d)·log + c`: the factor widens what the walk may cost, not what anyone pays.
//!
//! All arithmetic saturates at `u64::MAX`: a saturated count is still deterministic and
//! still over any budget.

pub(crate) const WORK_K: u64 = 1;
pub(crate) const WORK_C: u64 = 64;

/// How many times the update's own `k·(n + d)·log` the d walk may cost: 2, a fixed value. See the
/// module note.
pub(crate) const WALK_FACTOR: u64 = 2;

/// `⌈log₂(m + 2)⌉`, at least 1.
pub(crate) fn log_factor(m: u64) -> u64 {
    let x = m.saturating_add(2);
    // ⌈log₂ x⌉ for x ≥ 2 is the bit length of x − 1.
    u64::from(64 - (x - 1).leading_zeros())
}

/// The sender's charge: `k·n·log + c`.
pub(crate) fn sender_charge(n: u64, m: u64) -> u64 {
    WORK_K
        .saturating_mul(n)
        .saturating_mul(log_factor(m))
        .saturating_add(WORK_C)
}

/// One crossed run's debit to its author: `k·log`.
pub(crate) fn crossed_debit(m: u64) -> u64 {
    WORK_K.saturating_mul(log_factor(m))
}

/// The d walk's own units: `k·pops·log` (each pop is one ordered-queue operation).
pub(crate) fn walk_units(pops: u64, m: u64) -> u64 {
    WORK_K.saturating_mul(pops).saturating_mul(log_factor(m))
}

/// The whole update's units: `k·(n + d)·log + c`.
pub(crate) fn units(n: u64, d: u64, m: u64) -> u64 {
    WORK_K
        .saturating_mul(n.saturating_add(d))
        .saturating_mul(log_factor(m))
        .saturating_add(WORK_C)
}

/// What the d walk may cost: `WALK_FACTOR·k·(n + d)·log + c` (see the module note).
pub(crate) fn walk_bound(n: u64, d: u64, m: u64) -> u64 {
    WALK_FACTOR
        .saturating_mul(WORK_K)
        .saturating_mul(n.saturating_add(d))
        .saturating_mul(log_factor(m))
        .saturating_add(WORK_C)
}
