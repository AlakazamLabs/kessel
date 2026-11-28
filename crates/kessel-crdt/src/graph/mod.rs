//! The event graph: events stored run-length by agent, admission of
//! decoded updates, versions and causal queries, apply positions, work units.
//!
//! The graph stores them
//! **one entry per change**: a change is a run of consecutive seqs of one agent whose first
//! event carries explicit parents and whose later events each have the previous one as their
//! only parent (what `Engine::edit_as` makes, and what `kessel_crdt_model::text::Doc::edit_as`
//! makes). So an agent's history is a sorted, gap-free `Vec` of entries, looked up by binary
//! search, and `lamport(agent, seq) = entry.lamport + (seq − entry.start)`.
//!
//! **What it is not.** No text order (that is the text layer's): the graph carries each change's
//! payload
//! only as far as its digest; the text layer integrates the payload itself.
//!
//! **Raw ids.** Inside this module identities are plain `u64` pairs ([`RawId`]); the codec's
//! types (`AgentId`, `EventId`, `Version`, `ApplyPos`, ...) appear only in `bridge.rs`, which
//! is where the graph meets the public API.
//!
//! - Seqs are gap-free per agent from 0 (`core.qnt`'s `seqContiguous`), and an agent's events
//!   are causally ordered: `(a, s − 1)` is in the past of `(a, s)` (core.qnt's comment on
//!   `seqContiguous`). A gap is `MissingDeps` of the first missing seq; an agent that forks its
//!   own line (a run whose predecessor is not in its past) is `Equivocation`.
//! - [`ApplyPos`](crate::codec::id::ApplyPos) advances by one per change that adds events
//!   and never otherwise.
#![allow(dead_code)] // the engine calls most of it; tests use all of it

pub(crate) mod causal;
pub(crate) mod check;
pub(crate) mod compact;
pub(crate) mod cut;
pub(crate) mod decoded;
pub(crate) mod digest;
pub(crate) mod fold;
pub(crate) mod metering;
pub(crate) mod pset;
pub(crate) mod set_key;
pub(crate) mod stable;
pub(crate) mod store;
pub(crate) mod undo;
pub(crate) mod work;

pub(crate) use check::{CompactedRefusals, Plan, SettledDigests};
pub(crate) use decoded::{DecodedRun, DecodedUpdate};
pub(crate) use stable::RESIDENT_CAP;
pub(crate) use store::Graph;
#[allow(unused_imports)] // used by tests and by the engine
pub(crate) use {
    digest::DigestKey,
    store::{ContentDigest, Entry},
};

/// The largest seq or lamport the graph admits: 2^53 − 1, so that every counter can reach a
/// JS client exactly.
pub(crate) const COUNTER_MAX: u64 = crate::codec::id::MAX_JS_SAFE;

/// `(agent, seq)` as plain integers, ordered lexicographically (`kessel_crdt_model::text::Id`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RawId {
    pub(crate) agent: u64,
    pub(crate) seq: u64,
}

impl RawId {
    pub(crate) const fn new(agent: u64, seq: u64) -> RawId {
        RawId { agent, seq }
    }
}

/// Whether `agent` is a valid agent: `1..=2^53 − 1`.
pub(crate) const fn valid_agent(agent: u64) -> bool {
    agent != 0 && agent <= COUNTER_MAX
}
