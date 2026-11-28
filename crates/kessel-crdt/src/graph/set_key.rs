//! A run's external set is its HELD parents, plus, for each parent inside the update, the external
//! set of the in-update run holding it (closed through the in-update ancestors), sorted and
//! deduplicated. A parent neither held nor in the update adds nothing (the update is refused
//! `MPCE-E174` before any set is read). What "held" means is the caller's: at the door, the
//! replica holds the event; at the encoder, the event is outside the part. On every part the
//! encoder emits for a replica that lacks the part's runs, the two give the same set per run (the
//! equality row, `set_key_tests`).

use super::RawId;

/// The external set of a run whose first event names `parents`: each held parent, and the
/// external set of the in-update run holding each other parent (`in_update`: that run's set,
/// `None` when no run of the update holds it). Sorted, no duplicates.
pub(crate) fn content_run_set<'a, H, U>(parents: &[RawId], held: H, in_update: U) -> Vec<RawId>
where
    H: Fn(RawId) -> bool,
    U: Fn(RawId) -> Option<&'a [RawId]>,
{
    let mut out: Vec<RawId> = Vec::new();
    for &p in parents {
        if held(p) {
            out.push(p);
        } else if let Some(s) = in_update(p) {
            out.extend_from_slice(s);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}
