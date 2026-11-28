//! Identities carried by every store and wire byte format.
//!
//! An event is named by `(agent, seq)` ([`EventId`]), ordered lexicographically; it carries its
//! `parents` and a [`Lamport`] time; the last-write-wins key ([`Stamp`]) is `(lamport, agent)`,
//! compared in that order.

/// Largest agent ID, and largest value of any integer that reaches a JavaScript client:
/// 2^53 − 1.
pub const MAX_JS_SAFE: u64 = 9_007_199_254_740_991;

/// An agent: one author of events. Opaque to the engine: no names, emails or handles.
/// The host maps its participants (people, agents, devices, imports) onto
/// agents; the engine never mints one.
///
/// Valid values are `1..=MAX_JS_SAFE`. `0` is never an agent.
///
/// An agent may write again after a pause, and its sequence numbers continue where they
/// stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AgentId(u64);

/// An agent's sequence number: one per element op it ever authored (an inserted scalar, a
/// deleted scalar, a structured op), from 0, gap-free. u64 with checked arithmetic; an op
/// that would overflow is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Seq(u64);

/// Lamport time: `1 + max(lamport(parents))`, 0 for an event with no parents, derived from
/// the graph only, never from a clock. u64, checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Lamport(u64);

/// An event's identity: `(agent, seq)`, unique per document, ordered
/// lexicographically (agent first).
///
/// An element (a text scalar, a list element, a map write) is named by the `EventId` of the
/// op that created it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EventId {
    /// The author.
    pub agent: AgentId,
    /// Its sequence number.
    pub seq: Seq,
}

/// A run of consecutive event IDs of one agent: `agent`, seqs `start .. start + len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IdRun {
    /// The first event of the run.
    pub start: EventId,
    /// How many consecutive seqs it covers (at least 1).
    pub len: u64,
}

/// A last-write-wins order key: `(lamport, agent)`, compared in that order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Stamp {
    /// Lamport time first.
    pub lamport: Lamport,
    /// Then the agent: the tie-break.
    pub agent: AgentId,
}

/// A version: a frontier of the event graph (the set of events with no known successor),
/// standing for its causal closure. Sorted, duplicate-free.
///
/// **Contract: equal `Version` ⇒ equal content**, layout-free. Every
/// delete is an event, so two replicas, or a replica and its snapshot or fork, at the same
/// version hold the same texts, lists, maps, registers and existence states, whatever order
/// or grouping the events arrived in. Comparing versions is the whole content check: no state
/// bytes, delete sets or block layouts are compared.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Version(Vec<EventId>);

/// A version vector: for each agent, how many seqs of it a replica holds (the next seq it
/// expects). What a peer sends to ask for a diff. Sorted by agent; canonical.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct VersionVector(Vec<(AgentId, Seq)>);

/// A position in **this document's** apply order: the n-th change applied to it (local or
/// merged), from 0. Not shared between replicas.
///
/// At a migration from another engine, each imported version takes one
/// position, so the host keeps its own version numbers by keeping its version ↔
/// `ApplyPos` map in its store; the engine never renumbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ApplyPos(u64);

/// The store's incarnation epoch: changes whenever a store is restored from a
/// backup, so a frontier from another epoch is told to resync, never taken as a resend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Epoch(u64);

impl AgentId {
    /// The reserved import agent: a valid agent, used for the one import event per
    /// host version at a migration.
    pub const IMPORT: AgentId = AgentId(1);

    /// An agent from its host value: `Some` for `1..=MAX_JS_SAFE`, `None` for `0` (never an
    /// agent) and for values over 2^53 − 1. `1` is the import agent
    /// ([`Self::IMPORT`]) and is valid.
    pub const fn new(value: u64) -> Option<AgentId> {
        if value == 0 || value > MAX_JS_SAFE {
            None
        } else {
            Some(AgentId(value))
        }
    }

    /// The host value, in `1..=MAX_JS_SAFE`.
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Seq {
    /// A sequence number. Any u64 is a `Seq`; arithmetic on it is checked, and a
    /// decoder additionally refuses one over 2^53 − 1 where the format promises a JS-safe
    /// integer (`MPCE-E173`).
    pub const fn new(value: u64) -> Seq {
        Seq(value)
    }

    /// The value.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// `self + n`, or `None` on u64 overflow.
    pub const fn checked_add(self, n: u64) -> Option<Seq> {
        match self.0.checked_add(n) {
            Some(v) => Some(Seq(v)),
            None => None,
        }
    }
}

impl Lamport {
    /// A lamport time. Any u64 is a `Lamport`; it is derived from the graph by
    /// the caller, and arithmetic on it is checked.
    pub const fn new(value: u64) -> Lamport {
        Lamport(value)
    }

    /// The value.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// `self + n`, or `None` on u64 overflow.
    pub const fn checked_add(self, n: u64) -> Option<Lamport> {
        match self.0.checked_add(n) {
            Some(v) => Some(Lamport(v)),
            None => None,
        }
    }
}

impl Version {
    /// A version from a frontier's event IDs: `Some` only if they are strictly ascending
    /// (sorted, no duplicates), the canonical form (no hash order). The
    /// empty version is the empty document.
    pub fn from_sorted(ids: Vec<EventId>) -> Option<Version> {
        if ids.windows(2).all(|w| matches!(w, [a, b] if a < b)) {
            Some(Version(ids))
        } else {
            None
        }
    }

    /// The frontier's event IDs, strictly ascending.
    pub fn as_slice(&self) -> &[EventId] {
        &self.0
    }
}

impl VersionVector {
    /// A version vector from `(agent, next seq)` pairs: `Some` only if the agents are
    /// strictly ascending (sorted, no duplicates) and no entry has seq 0. An agent with no
    /// seqs held is omitted, so each vector has exactly one canonical form.
    pub fn from_sorted(entries: Vec<(AgentId, Seq)>) -> Option<VersionVector> {
        let sorted = entries
            .windows(2)
            .all(|w| matches!(w, [(a, _), (b, _)] if a < b));
        let no_zero = entries.iter().all(|(_, s)| s.0 > 0);
        if sorted && no_zero {
            Some(VersionVector(entries))
        } else {
            None
        }
    }

    /// The entries, agents strictly ascending, every seq ≥ 1.
    pub fn as_slice(&self) -> &[(AgentId, Seq)] {
        &self.0
    }
}

/// A requester's decode limits, sent with its version vector: the three a responder cuts a diff's parts under, field by field the smaller of
/// its own and these (raised to `Limits::FLOOR` first). On the wire a fixed set of three
/// varints; a longer hint is refused (`CountOverBound { bound: "vv_hint" }`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LimitsHint {
    /// The requester's `Limits::frame_bytes`.
    pub frame_bytes: u64,
    /// The requester's `Limits::events_per_update`.
    pub events_per_update: u32,
    /// The requester's `Limits::agents_per_relay`.
    pub agents_per_relay: u32,
}

impl LimitsHint {
    /// A hint with these values (each at least 1, `frame_bytes` JS-safe: else it doesn't
    /// encode).
    pub const fn new(
        frame_bytes: u64,
        events_per_update: u32,
        agents_per_relay: u32,
    ) -> LimitsHint {
        LimitsHint {
            frame_bytes,
            events_per_update,
            agents_per_relay,
        }
    }

    /// The hint for a requester at `limits`.
    pub const fn of(limits: &crate::codec::Limits) -> LimitsHint {
        LimitsHint {
            frame_bytes: limits.frame_bytes as u64,
            events_per_update: limits.events_per_update,
            agents_per_relay: limits.agents_per_relay,
        }
    }
}

/// One part of a version vector (wire frame kind 4, "vv range"): a half-open agent range `[lo, hi)` (`hi` `None`: to the end of the ID space),
/// the sender's entries inside it, sorted, and its limits hint. The parts of one request cover
/// the whole ID space from agent 1, in order, so an agent in a part's range that the part doesn't
/// list is one the sender holds nothing of. A part's entries are bounded by its bytes only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VvPart {
    lo: AgentId,
    hi: Option<AgentId>,
    entries: VersionVector,
    hint: Option<LimitsHint>,
}

impl VvPart {
    /// A part: `Some` only if `lo < hi` and every entry's agent is in `[lo, hi)`.
    pub fn new(
        lo: AgentId,
        hi: Option<AgentId>,
        entries: VersionVector,
        hint: Option<LimitsHint>,
    ) -> Option<VvPart> {
        let fits = |a: AgentId| a >= lo && hi.is_none_or(|h| a < h);
        if hi.is_some_and(|h| h <= lo) || !entries.as_slice().iter().all(|(a, _)| fits(*a)) {
            return None;
        }
        Some(VvPart {
            lo,
            hi,
            entries,
            hint,
        })
    }

    /// The range's first agent.
    pub fn lo(&self) -> AgentId {
        self.lo
    }

    /// The range's end (exclusive), `None` for the end of the ID space.
    pub fn hi(&self) -> Option<AgentId> {
        self.hi
    }

    /// The sender's entries in the range.
    pub fn entries(&self) -> &VersionVector {
        &self.entries
    }

    /// The sender's limits hint, if it sent one.
    pub fn hint(&self) -> Option<LimitsHint> {
        self.hint
    }
}

impl ApplyPos {
    /// The first change's position.
    pub const ZERO: ApplyPos = ApplyPos(0);

    /// The next position, or `None` on u64 overflow.
    pub const fn checked_next(self) -> Option<ApplyPos> {
        match self.0.checked_add(1) {
            Some(v) => Some(ApplyPos(v)),
            None => None,
        }
    }

    /// The value.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// A position read back from a record (decode side only).
    #[allow(dead_code)] // used by the record decoder
    #[doc(hidden)]
    pub const fn from_stored(value: u64) -> ApplyPos {
        ApplyPos(value)
    }

    /// A position decoded from a record.
    pub(crate) const fn new(value: u64) -> ApplyPos {
        ApplyPos(value)
    }
}

impl Epoch {
    /// An epoch: any u64; a host picks a new one whenever it restores a store.
    pub const fn new(value: u64) -> Epoch {
        Epoch(value)
    }

    /// The value.
    pub const fn get(self) -> u64 {
        self.0
    }
}
