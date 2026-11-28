//! The decoded update the graph admits: a plain in-crate struct for now.
//!
//! **Where the codec plugs in.** `crate::codec::Door::decode_update` will
//! return `Door::Update`, a decoded, bounded, canonical update. Until it lands, this struct
//! stands in for it, with exactly what the graph reads. When it lands, `bridge.rs` converts
//! `Door::Update` into this (or this struct becomes a view over it); nothing else in
//! `graph/` changes. The decoder already guarantees: bounded counts,
//! `parents` strictly ascending, at most `Limits::parents_per_event` parents, integers ≤
//! 2^53 − 1, and `len ≥ 1`. The graph re-checks what it relies on (agents, counters, the
//! parents' order, `len`) rather than trusting the type, so a codec bug is an `Invariant`
//! refusal here, never a panic or a corrupt graph.

use super::RawId;

/// One decoded update: runs in any order (the graph sorts them causally).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) struct DecodedUpdate {
    /// The runs, one per change.
    pub(crate) runs: Vec<DecodedRun>,
    /// The update's size in bytes as it arrived. 0 for a local change.
    pub(crate) wire_bytes: u64,
}

/// One change as carried by an update: `len` consecutive seqs of `agent` from `start`. The
/// first event's parents are `parents`; every later event's only parent is the event before
/// it. Its lamport is `lamport` for the first event and one more for each later one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecodedRun {
    pub(crate) agent: u64,
    pub(crate) start: u64,
    pub(crate) len: u64,
    pub(crate) lamport: u64,
    /// The first event's parents, strictly ascending.
    pub(crate) parents: Vec<RawId>,
    /// The run's ops, in the codec's canonical bytes. Opaque to the graph: it is covered by
    /// the change's keyed digest.
    /// Set
    /// only by the engine (`body_runs_for`), never from what a wire or a record says.
    pub(crate) payload: Option<Vec<u8>>,
    /// Whether any op is not a plain delete (an insert or a purge): `Checked::delete_only`'s
    /// input, its only reader.
    pub(crate) inserts: bool,
    pub(crate) provenance: bool,
    pub(crate) purged: bool,
    /// Whether the run is merge-only (every op a merge: a fold's merge). The
    /// door judges a merge's lamport and agent line at its chain's content tail, and asks a merge
    /// nothing that reads S. Set only by the engine
    /// (`body_runs_for`) from the run's ops; the walk-only views built from wire runs leave it false.
    pub(crate) merge: bool,
}

impl DecodedRun {
    /// The run's first event.
    pub(crate) fn first(&self) -> RawId {
        RawId::new(self.agent, self.start)
    }

    /// One past the run's last seq (unchecked: valid only after the overflow check).
    pub(crate) fn end(&self) -> u64 {
        self.start.saturating_add(self.len)
    }
}
