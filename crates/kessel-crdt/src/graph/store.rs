//! The graph's state: per agent, its changes as a sorted, gap-free `Vec` of entries; the
//! frontier; the apply position; counters.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::codec::id::ApplyPos;

use super::digest::{content_digest_keyed, structure_digest, DigestKey};
use super::{DecodedRun, RawId};

/// One change: `len` consecutive seqs of its agent from `start`.
/// A change's keyed content digest, computed only when something needs it (interface
/// r1.8). Whichever state a replica holds, a change's digest is one value: the host's records
/// determine it, so a load, a settle and a recompute agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContentDigest {
    /// Computed, or read from a checkpoint.
    Known([u8; 32]),
    /// Its record holds the content, and nobody needed the digest yet.
    Owed,
    /// A purge erased the content: there is nothing to recompute, ever.
    Erased,
}

impl ContentDigest {
    /// As a checkpoint holds it (`None`: erased).
    pub(crate) fn from_checkpoint(d: Option<[u8; 32]>) -> ContentDigest {
        d.map_or(ContentDigest::Erased, ContentDigest::Known)
    }

    /// The digest, if it is known.
    pub(crate) fn known(self) -> Option<[u8; 32]> {
        match self {
            ContentDigest::Known(d) => Some(d),
            _ => None,
        }
    }

    pub(crate) fn is_erased(self) -> bool {
        self == ContentDigest::Erased
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) start: u64,
    pub(crate) len: u64,
    /// The first event's lamport; event `start + i` has `lamport + i`.
    pub(crate) lamport: u64,
    /// The first event's parents, strictly ascending.
    pub(crate) parents: Vec<RawId>,
    pub(crate) content: ContentDigest,
    /// The apply position of the change that brought it (persisted with its record).
    pub(crate) at: ApplyPos,
    /// The apply position of the first change naming this change's last event as a direct
    /// parent (0: none yet). Every descendant of that event descends through such a change
    /// (nothing else follows the last event of a change), so the event is in the frontier of the
    /// changes at positions `≤ p` exactly when `at ≤ p < covered` (or `covered` is 0): the d
    /// cut's frontier test (`cut.rs`). Set once, as the first such child is applied; never
    /// stored (a load rebuilds it from the records).
    pub(crate) covered: u64,
}

/// Why a restore refused: the load check (`MPCE-E563`); a change that names a parent compacted
/// below its prefix's kept changes and whose lamport is above what its parents allow (such a parent
/// allows at most that prefix's ceiling + 1, a readable parent its lamport + 1: `MPCE-E1002`); or a
/// change naming two parents on one agent's line (`MPCE-E1000`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestoreRefused {
    /// `MPCE-E563`.
    Check,
    /// `MPCE-E1002`.
    LamportAboveCeiling,
    /// `MPCE-E1000`: a change naming two parents on one agent's line.
    OwnLineParents {
        /// The change's first event.
        event: crate::codec::id::EventId,
    },
}

impl RestoreRefused {
    /// From [`Graph::restore_checked`]'s flag.
    pub(crate) fn of(ceiling: bool) -> RestoreRefused {
        if ceiling {
            RestoreRefused::LamportAboveCeiling
        } else {
            RestoreRefused::Check
        }
    }
}

impl Entry {
    /// The keyed structure digest of this change (`agent`'s), from its fields: ids,
    /// length, lamport and parents, no content. Not kept: computed where a digest itself is
    /// needed.
    pub(crate) fn structure_digest(&self, key: &DigestKey, agent: u64) -> [u8; 32] {
        structure_digest(
            key,
            agent,
            self.start,
            self.len,
            self.lamport,
            &self.parents,
        )
    }

    /// [`Entry::structure_digest`] from the prepared key (two compressions fewer).
    pub(crate) fn structure_digest_keyed(
        &self,
        keyed: &super::digest::Keyed,
        agent: u64,
    ) -> [u8; 32] {
        let run = DecodedRun {
            agent,
            start: self.start,
            len: self.len,
            lamport: self.lamport,
            parents: self.parents.clone(),
            payload: None,
            inserts: false,
            provenance: false,
            purged: false,
            merge: false,
        };
        super::digest::run_structure_keyed(keyed, &run)
    }

    /// One past its last seq. `start + len ≤ 2^53` by admission, so this can't overflow.
    pub(crate) fn end(&self) -> u64 {
        self.start.saturating_add(self.len)
    }

    /// The lamport of seq `seq` of this entry (`start ≤ seq < end`).
    pub(crate) fn lamport_at(&self, seq: u64) -> u64 {
        self.lamport.saturating_add(seq.saturating_sub(self.start))
    }
}

/// One agent's changes.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) struct AgentLog {
    /// Sorted by `start`, gap-free from 0.
    pub(crate) entries: crate::cmap::ChunkVec<Entry>,
    /// Work units charged for its own updates.
    pub(crate) charged: u64,
    /// Work units debited for runs of it that others' updates crossed.
    pub(crate) debited: u64,
    /// The stability frontier's mark on this agent's line: its events `(agent, s)` with
    /// `s < stable` are in S. S is causally closed and an agent's events are
    /// causally ordered, so S holds a prefix of every agent's line (`stable.rs`).
    pub(crate) stable: u64,
    /// The starts of this agent's changes that are not pure-line, sorted (a change is pure-line
    /// when its first event's only parent is the agent's previous event): the d walk's
    /// agent-line jump (`causal.rs`) skips the pure-line changes between two of them in O(log).
    pub(crate) ext: crate::cmap::ChunkVec<u64>,
    /// The compacted prefix (`compact.rs`): seqs below its `next` have no entry. They
    /// are in S, so in the past of every event admitted since. Boxed, and only once the agent
    /// compacts: the agent map's slots stay small ([`AgentLog::prefix`] reads it).
    pub(crate) pfx: Option<Box<super::compact::Prefix>>,
    /// The starts of this agent's held changes that another agent's change names as a parent
    /// (any event of the change, interior or last): the d walk's jump on f's
    /// flag alone (`causal.rs`) stops above the nearest one. Derived from the held changes alone:
    /// rebuilt on load, pruned with the compacted prefix, never stored or sent. Boxed and `None`
    /// until the first mark, so a line no other agent names costs nothing on the heap.
    pub(crate) ext_child: Option<Box<crate::cmap::ChunkMap<u64, ()>>>,
}

impl AgentLog {
    /// The heap bytes of `ext_child` (its box and its nodes).
    pub(crate) fn ext_child_bytes(&self) -> usize {
        self.ext_child.as_deref().map_or(0, |m| {
            std::mem::size_of::<crate::cmap::ChunkMap<u64, ()>>() + m.heap_bytes()
        })
    }

    /// Mark the change starting at `start` as named by another agent (once): O(log marks) in any
    /// order. A peer picks the order its changes name this line's, so no order may cost more.
    pub(crate) fn mark_ext_child(&mut self, start: u64) {
        let m = self.ext_child.get_or_insert_with(Box::default);
        if !m.contains_key(&start) {
            m.insert(start, ());
        }
    }

    /// The highest marked start strictly below `start`.
    pub(crate) fn ext_child_below(&self, start: u64) -> Option<u64> {
        let m = self.ext_child.as_deref()?;
        m.floor(&start.checked_sub(1)?).map(|(s, ())| s)
    }

    /// Whether the change starting at `start` is marked.
    pub(crate) fn has_ext_child(&self, start: u64) -> bool {
        self.ext_child
            .as_deref()
            .is_some_and(|m| m.contains_key(&start))
    }

    /// Drop the marks below `next` (compaction); the heap bytes freed.
    pub(crate) fn prune_ext_child(&mut self, next: u64) -> usize {
        let before = self.ext_child_bytes();
        if let Some(m) = self.ext_child.as_deref() {
            if m.iter().next().is_some_and(|(s, ())| *s < next) {
                let kept = m.range_from(&next).map(|(s, ())| (*s, ())).collect();
                let kept = crate::cmap::ChunkMap::from_sorted(kept);
                self.ext_child = (kept.len() > 0).then(|| Box::new(kept));
            }
        }
        before.saturating_sub(self.ext_child_bytes())
    }

    /// The next seq: one past the last held.
    pub(crate) fn next_seq(&self) -> u64 {
        self.entries.last().map_or(self.prefix().next, Entry::end)
    }

    /// Whether seq `seq` is in the compacted prefix (it has no entry).
    pub(crate) fn compacted(&self, seq: u64) -> bool {
        seq < self.prefix().next
    }

    /// Its compacted prefix (empty when it never compacted).
    pub(crate) fn prefix(&self) -> &super::compact::Prefix {
        self.pfx.as_deref().unwrap_or(&super::compact::EMPTY)
    }

    /// The entry holding `seq`.
    pub(crate) fn entry_of(&self, seq: u64) -> Option<&Entry> {
        let i = self.entries.partition_point(|e| e.start <= seq);
        let e = self.entries.get(i.checked_sub(1)?)?;
        (seq < e.end()).then_some(e)
    }

    /// The entry starting exactly at `start`.
    pub(crate) fn entry_at(&self, start: u64) -> Option<&Entry> {
        let i = self
            .entries
            .binary_search_by_key(&start, |e| e.start)
            .ok()?;
        self.entries.get(i)
    }
}

/// Process-wide replica numbers, so a `Checked` token can tell its replica (E188). Never part
/// of the state, never encoded, never in a merge decision.
static NEXT_REPLICA: AtomicU64 = AtomicU64::new(1);

fn fresh_replica() -> u64 {
    NEXT_REPLICA.fetch_add(1, Ordering::Relaxed)
}

/// The event graph of one replica. A clone is cheap (its lines and apply order are
/// copy-on-write chunks): what a read snapshot holds.
#[derive(Clone, Debug)]
pub(crate) struct Graph {
    pub(crate) agents: crate::cmap::ChunkMap<u64, AgentLog>,
    /// The events with no known successor, sorted (a `Version`).
    pub(crate) frontier: BTreeSet<RawId>,
    /// The last apply position taken (`ApplyPos::ZERO`: nothing applied yet).
    pub(crate) applied: ApplyPos,
    pub(crate) events: u64,
    pub(crate) changes: u64,
    /// The bytes the listed changes take in a checkpoint's graph section (single-replica mode's
    /// gauge): each entry's encoded size with its content digest counted present (an
    /// erased one writes 32 bytes less, so this is an upper bound). Kept at `push_entry` and at
    /// a compaction's drop ([`super::metering::ckpt_entry_bytes`]).
    pub(crate) ckpt_change_bytes: u64,
    /// The largest agent ID this graph has held (never lowered): the gauge's ID width.
    pub(crate) max_agent: u64,
    /// The recent (start, lamport) pairs every agent's compacted prefix keeps once all its changes
    /// are compacted (the gauge for single-replica mode's compacted checkpoint): per agent,
    /// [`super::metering::prefix_pairs`] of its change count. Kept at
    /// `push_entry` and at a compacted restore; a compaction leaves it (it moves no change count).
    pub(crate) ckpt_prefix_pairs: u64,
    /// Work units spent since this replica was made or loaded (`Meter::work_units`).
    pub(crate) work_total: u64,
    /// Work units of its own upkeep since then, recomputing content digests it owed itself (a
    /// resend's, `settle_digests`'s, `settle_named`'s): `Meter::maintenance_units`, with
    /// `deferred_units`.
    pub(crate) maintenance_total: u64,
    /// Changes applied since this replica was made or loaded (`Meter::changes_applied`).
    pub(crate) changes_applied: u64,
    pub(crate) key: DigestKey,
    /// `key`, ready to MAC with (the change digests of every run this graph takes).
    pub(crate) keyed: super::digest::Keyed,
    pub(crate) replica: u64,
    /// The key of this replica's persistent sets' hashers (`graph::pset`): derived from the host's
    /// store secret and the store's nonce, set by the store
    /// (`Store::sync_pset_key`); a bare graph's is the fixed public [`super::pset::PSetKey::BARE`]
    /// until a store sets it (no digest-key byte reaches it). Shapes trees and hashes only.
    pub(crate) pset_key: super::pset::PSetKey,
    /// The stability frontier S: the maximal events of S, sorted; empty while
    /// nothing is known to be stable (then the d walk is metered against the update's own
    /// bound instead). See `stable.rs`.
    pub(crate) stable: BTreeSet<RawId>,
    /// Changes wholly inside S (`resident_runs = changes − stable_changes`).
    pub(crate) stable_changes: u64,
    /// The agents with an event above S, by top lamport: what σ walks (`stable.rs`'s `AboveS`).
    /// Derived from the lines and the marks, never state.
    pub(crate) above_s: super::stable::AboveS,
    /// W: the changes not wholly in S, each weighing
    /// [`Graph::change_weight`] (max(1, its parents of another agent)). Added to when a change is
    /// written, less a change's weight when S's advance makes it whole; never by walking (`stable.rs`,
    /// `Graph::d_hat`). Derived from the entries and the marks, so no digest reads it.
    pub(crate) weight_above: u64,
    pub(crate) compacted: u64,
    /// Whether S's advance compacts (`Graph::maybe_compact`). On for every document
    /// (`Doc` turns it on); off for a bare graph, so the graph's own walk tests and property tests keep
    /// comparing the floored walk with the full one below S.
    pub(crate) compaction: bool,
    /// Changes whose structure digest a compaction computed (it is not kept with the change:
    /// `Entry::structure_digest`), for tests and benches; each is charged to `work_total`.
    pub(crate) deferred_digests: u64,
    pub(crate) order: crate::cmap::ChunkVec<(u64, u64)>,
    /// A forward-only cursor over `order`: the frontier of its first `.0` changes.
    pub(crate) prefix: (usize, BTreeSet<RawId>),
    /// The resident cap (`MPCE-E963`): most changes above S. A backstop to the host's
    /// backpressure; see `stable.rs`.
    pub(crate) resident_cap: u64,
    /// The graph's heap bytes, kept incrementally (`Meter::heap_bytes`' graph part;
    /// `metering.rs`).
    pub(crate) heap: u64,
    /// The apply-position index (the d cut, `cut.rs`): item `i` is, after the changes at
    /// position `pos_from + i + 1`, the number of changes applied so far and the frontier's width
    /// then, packed in one word (`cut::pack`).
    pub(crate) pos_index: crate::cmap::ChunkVec<u64>,
    /// The positions the index starts after (0: from the first; a graph rebuilt from later
    /// positions only knows the prefixes from there, and the cut refuses older bases).
    pub(crate) pos_from: u64,
    pub(crate) compacted_max_at: u64,
    /// The TIERED agents, each its floor only
    /// (`compact::Floor`): no `AgentLog` in `agents`; disjoint from it.
    pub(crate) floor: crate::cmap::ChunkMap<u64, super::compact::Floor>,
    /// The changes the floor holds (the tiered agents', and a returning agent's from before it was
    /// tiered): counted in `changes` and `compacted` as they were.
    pub(crate) floor_changes: u64,
    /// Whether the index is complete: false once a change arrives at a position below the last
    /// one or past a gap (never by admission; a restored graph whose positions skip one), and
    /// then the cut is never used.
    pub(crate) cut_index_ok: bool,
    /// Which way this graph's checks went (`Doc::fast_path_hits`).
    pub(crate) hits: crate::meter::FastPathHits,
    /// Work units of recomputes done through `&self` (a checkpoint's): `Meter::maintenance_units`
    /// holds them too.
    pub(crate) deferred_units: DeferredUnits,
    pub(crate) ckpt_compaction: DeferredUnits,
    /// The Swap stages deferred for changes above S (`MPCE-E1086`): `Meter::cut_swap_deferrals`.
    pub(crate) swap_deferrals: DeferredUnits,
}

/// Work units added through `&self`.
#[derive(Debug, Default)]
pub(crate) struct DeferredUnits(std::sync::atomic::AtomicU64);

impl Clone for DeferredUnits {
    fn clone(&self) -> Self {
        DeferredUnits(std::sync::atomic::AtomicU64::new(self.get()))
    }
}

impl DeferredUnits {
    pub(crate) fn add(&self, units: u64) {
        self.0
            .fetch_add(units, std::sync::atomic::Ordering::Relaxed);
    }
    pub(crate) fn get(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Graph {
    /// An empty graph whose change digests use `key`.
    pub(crate) fn new(key: DigestKey) -> Graph {
        Graph {
            agents: crate::cmap::ChunkMap::new(),
            frontier: BTreeSet::new(),
            applied: ApplyPos::ZERO,
            events: 0,
            changes: 0,
            ckpt_change_bytes: 0,
            max_agent: 0,
            ckpt_prefix_pairs: 0,
            work_total: 0,
            maintenance_total: 0,
            changes_applied: 0,
            pset_key: super::pset::PSetKey::BARE,
            keyed: super::digest::Keyed::new(&key),
            key,
            replica: fresh_replica(),
            stable: BTreeSet::new(),
            stable_changes: 0,
            above_s: super::stable::AboveS::default(),
            weight_above: 0,
            compacted: 0,
            compaction: false,
            deferred_digests: 0,
            order: crate::cmap::ChunkVec::default(),
            prefix: (0, BTreeSet::new()),
            resident_cap: super::stable::RESIDENT_CAP,
            heap: super::metering::EMPTY_GRAPH_BYTES,
            pos_index: crate::cmap::ChunkVec::default(),
            pos_from: 0,
            compacted_max_at: 0,
            floor: crate::cmap::ChunkMap::new(),
            floor_changes: 0,
            cut_index_ok: true,
            hits: crate::meter::FastPathHits::default(),
            deferred_units: DeferredUnits::default(),
            ckpt_compaction: DeferredUnits::default(),
            swap_deferrals: DeferredUnits::default(),
        }
    }

    /// This graph is a cut's compacted state
    /// about to replace `live` at an idle adopt; its LIVE-ONLY fields are taken from `live`. Every
    /// field of `Graph` is classified here, by an exhaustive destructure (a new field doesn't compile
    /// until it is):
    /// - state, the compacted state's own: `agents` (but each agent's meters, below), `frontier`,
    ///   `applied`, `events`, `changes`, `stable`, `stable_changes`, `compacted`, `compacted_max_at`,
    ///   `floor`, `floor_changes` (the tiered agents);
    /// - derived from that state, the compacted state's own and compared with a load's field by field
    ///   (by a row): `ckpt_change_bytes`, `max_agent`, `ckpt_prefix_pairs`, `above_s`,
    ///   `weight_above`, `order`, `prefix`, `heap`, `pos_index`, `pos_from`, `cut_index_ok`;
    /// - carried from `live` (meters, keys, the replica number, switches): `work_total`,
    ///   `maintenance_total`, `changes_applied`, `key`, `keyed`, `replica`, `pset_key` (taken after
    ///   the store's adopt re-synced it), `compaction` (the mode's off; the working copy's step set it
    ///   on), `plants`, `deferred_digests`, `resident_cap`, `hits`, `deferred_units`,
    ///   `ckpt_compaction` (the cut's units already added); each agent's `charged` and `debited`;
    ///   tests only: `mutant`, `dhat_undercount`;
    /// - fresh, as on a fork: `plant_hits` (a test-only counter).
    ///
    /// (Two test-only bugs: `work_total` left as the working copy's; the replica number left as the
    /// working copy's.)
    pub(crate) fn carry_live(&mut self, live: &Graph) {
        let Graph {
            agents,
            frontier: _,
            applied: _,
            events: _,
            changes: _,
            ckpt_change_bytes: _,
            max_agent: _,
            ckpt_prefix_pairs: _,
            work_total,
            maintenance_total,
            changes_applied,
            key,
            keyed,
            replica,
            pset_key,
            stable: _,
            stable_changes: _,
            above_s: _,
            weight_above: _,
            compacted: _,
            compaction,
            deferred_digests,
            order: _,
            prefix: _,
            resident_cap,
            heap: _,
            pos_index: _,
            pos_from: _,
            compacted_max_at: _,
            floor: _,
            floor_changes: _,
            cut_index_ok: _,
            hits,
            deferred_units,
            ckpt_compaction,
            swap_deferrals,
        } = live;
        if !false {
            self.work_total = *work_total;
        }
        self.maintenance_total = *maintenance_total;
        self.changes_applied = *changes_applied;
        self.key = key.clone();
        self.keyed = keyed.clone();
        if !false {
            self.replica = *replica;
        }
        self.pset_key = pset_key.clone();
        self.compaction = *compaction;
        self.deferred_digests = *deferred_digests;
        self.resident_cap = *resident_cap;
        self.hits = *hits;
        self.deferred_units = deferred_units.clone();
        self.ckpt_compaction = ckpt_compaction.clone();
        self.swap_deferrals = swap_deferrals.clone();
        // each agent's meters, by agent: an agent the compacted state holds is one the
        // live graph holds (the same changes)
        for (a, l) in agents.iter() {
            if let Some(mine) = self.agents.get_mut(a) {
                mine.charged = l.charged;
                mine.debited = l.debited;
            }
        }
    }

    /// A writable copy with its own replica number (a `Checked` token of this graph is
    /// refused on the copy). The copy continues this graph's apply positions.
    pub(crate) fn fork(&self) -> Graph {
        Graph {
            agents: self.agents.clone(),
            frontier: self.frontier.clone(),
            applied: self.applied,
            events: self.events,
            changes: self.changes,
            ckpt_change_bytes: self.ckpt_change_bytes,
            max_agent: self.max_agent,
            ckpt_prefix_pairs: self.ckpt_prefix_pairs,
            work_total: self.work_total,
            maintenance_total: self.maintenance_total,
            changes_applied: self.changes_applied,
            key: self.key.clone(),
            keyed: self.keyed.clone(),
            replica: fresh_replica(),
            pset_key: self.pset_key.clone(),
            stable: self.stable.clone(),
            stable_changes: self.stable_changes,
            above_s: self.above_s.clone(),
            weight_above: self.weight_above,
            compacted: self.compacted,
            compaction: self.compaction,
            deferred_digests: self.deferred_digests,
            order: self.order.clone(),
            prefix: self.prefix.clone(),
            resident_cap: self.resident_cap,
            heap: self.heap,
            pos_index: self.pos_index.clone(),
            pos_from: self.pos_from,
            compacted_max_at: self.compacted_max_at,
            floor: self.floor.clone(),
            floor_changes: self.floor_changes,
            cut_index_ok: self.cut_index_ok,
            hits: self.hits,
            deferred_units: self.deferred_units.clone(),
            ckpt_compaction: self.ckpt_compaction.clone(),
            swap_deferrals: self.swap_deferrals.clone(),
        }
    }

    /// The next seq `agent` would take (0 if it never wrote).
    /// M, the count every work charge's log factor ⌈log₂(M + 2)⌉ reads: the
    /// graph's events, a DERIVED count (Σ over the agents of the compacted prefix's `next` plus the
    /// resident entries' lengths, built by `push_entry` and a restore from those parts; no stored
    /// count of changes feeds a charge). The same on a plain and a compacted replica of one state,
    /// at any S. Under a test-only bug: the stored change count.
    pub(crate) fn charge_m(&self) -> u64 {
        if false {
            self.changes
        } else {
            self.events
        }
    }

    pub(crate) fn next_seq(&self, agent: u64) -> u64 {
        match self.agents.get(&agent) {
            Some(l) => l.next_seq(),
            None => self.floor_next(agent),
        }
    }

    /// A tiered agent's floor's next seq (0 when it isn't tiered): S's mark on its line and
    /// its next seq.
    pub(crate) fn floor_next(&self, agent: u64) -> u64 {
        self.floor.get(&agent).map_or(0, |f| f.next)
    }

    /// The next seq a run's start is judged by: `check_update`'s step 3 and its contiguity, and a
    /// local change's start ([`Graph::next_seq`]). Under a test-only bug a tiered agent's floor is
    /// dropped here (0) and from `below_s_cut`, what a returning
    /// author and a late resend are judged by; the load and the reads keep it, so the bug judges
    /// exactly those two.
    pub(crate) fn judged_next_seq(&self, agent: u64) -> u64 {
        if false && !self.agents.contains_key(&agent) {
            return 0;
        }
        self.next_seq(agent)
    }

    /// One past the compacted seqs of `agent`: its prefix's next, or its floor's (a tiered agent).
    pub(crate) fn compacted_next(&self, agent: u64) -> u64 {
        match self.agents.get(&agent) {
            Some(l) => l.prefix().next,
            None => self.floor.get(&agent).map_or(0, |f| f.next),
        }
    }

    /// The entry holding event `id`.
    pub(crate) fn entry_of(&self, id: RawId) -> Option<&Entry> {
        self.agents.get(&id.agent)?.entry_of(id.seq)
    }

    /// Whether event `id` is held.
    pub(crate) fn has(&self, id: RawId) -> bool {
        match self.agents.get(&id.agent) {
            Some(l) => id.seq < l.next_seq(),
            // a tiered agent: its floor, read directly (a test-only bug
            // drops it from `next_seq` and `below_s_cut` only)
            None => self.floor.get(&id.agent).is_some_and(|f| id.seq < f.next),
        }
    }

    /// The lamport of a held event: from its entry, or for the top of a compacted prefix the
    /// lamport kept with it. `None` for an event deeper in a compacted prefix.
    pub(crate) fn lamport_of(&self, id: RawId) -> Option<u64> {
        match self.entry_of(id) {
            Some(e) => Some(e.lamport_at(id.seq)),
            None => match self.agents.get(&id.agent) {
                Some(l) => l.prefix().lamport_of(id.seq),
                // a tiered agent: its top's lamport alone
                None => self
                    .floor
                    .get(&id.agent)
                    .and_then(|f| (id.seq + 1 == f.next).then_some(f.top_lamport())),
            },
        }
    }

    /// Whether event `id` is in a compacted prefix.
    pub(crate) fn compacted(&self, id: RawId) -> bool {
        id.seq < self.compacted_next(id.agent)
    }

    /// The frontier, sorted.
    pub(crate) fn frontier(&self) -> Vec<RawId> {
        bench_count!(GraphFrontierCopy, self.frontier.len());
        self.frontier.iter().copied().collect()
    }

    /// Per agent, the next seq (agents that wrote, sorted): a version vector.
    pub(crate) fn version_vector(&self) -> Vec<(u64, u64)> {
        let mut v: Vec<(u64, u64)> = self
            .agents
            .iter()
            .map(|(a, l)| (*a, l.next_seq()))
            .collect();
        // the tiered agents, disjoint from `agents`
        v.extend(self.floor.iter().map(|(a, f)| (*a, f.next)));
        v.sort_unstable();
        v
    }

    /// The last apply position taken.
    pub(crate) fn applied_through(&self) -> ApplyPos {
        self.applied
    }

    /// Erase a change's content digest with its content (a purged run's digest is
    /// destroyed with it). Its structure digest stays: it holds no content.
    /// `false` if no change starts at `id`.
    pub(crate) fn erase_digest(&mut self, id: RawId) -> bool {
        let Some(log) = self.agents.get_mut(&id.agent) else {
            return false;
        };
        match log.entries.binary_search_by_key(&id.seq, |e| e.start) {
            Ok(i) => match log.entries.get_mut(i) {
                Some(e) => {
                    e.content = ContentDigest::Erased;
                    true
                }
                None => false,
            },
            Err(_) => false,
        }
    }

    /// Keep a settled digest: an owed one becomes known, or erased if its record holds no content
    /// any more. Anything else stays as it is (an erased digest never comes back).
    pub(crate) fn settle_digest(&mut self, id: RawId, d: Option<[u8; 32]>) {
        let Some(log) = self.agents.get_mut(&id.agent) else {
            return;
        };
        if let Ok(i) = log.entries.binary_search_by_key(&id.seq, |e| e.start) {
            if log
                .entries
                .get(i)
                .is_some_and(|e| e.content == ContentDigest::Owed)
            {
                if let Some(e) = log.entries.get_mut(i) {
                    e.content = ContentDigest::from_checkpoint(d);
                }
            }
        }
    }

    /// `StoreMutant::AdoptKeepsCutDigests` (does nothing outside test builds).
    #[allow(unused_variables)]
    pub(crate) fn overwrite_digest(&mut self, id: RawId, d: Option<[u8; 32]>) {}

    /// Append a checked new run (admission's last step; see `check::Plan`). The caller has
    /// checked contiguity, parents, lamport and counters.
    ///
    /// `named`: a later run of the same change names this run's last event as a parent, so it is
    /// covered from `at` already (`Entry::covered`: set here, not by a write when that run comes).
    ///
    /// `undo`: the append's undo log, noting each frontier change made here when armed.
    pub(crate) fn push_run(
        &mut self,
        run: &DecodedRun,
        at: ApplyPos,
        named: bool,
        mut undo: Option<&mut super::undo::FrontierUndo>,
    ) {
        let content = match run.payload {
            None => ContentDigest::Owed,
            Some(_) => {
                ContentDigest::Known(phase!(GpContent, content_digest_keyed(&self.keyed, run)))
            }
        };
        span!(GpRest);
        for p in &run.parents {
            // (a test-only bug: the removal isn't noted)
            let note = !false;
            if self.frontier.remove(p) && note {
                if let Some(u) = undo.as_deref_mut() {
                    u.note(super::undo::FrontierOp::Removed(*p));
                }
            }
            self.cover(*p, at.get());
        }
        // The run's own events chain, so only its last event can be maximal. Its agent's
        // predecessor is in its past (checked), so it is not in the frontier unless it is a
        // parent (removed above).
        let tip = RawId::new(run.agent, run.end().saturating_sub(1));
        self.frontier.insert(tip);
        if let Some(u) = undo {
            u.note(super::undo::FrontierOp::Inserted {
                tip,
                start: run.start,
            });
        }
        self.push_entry(
            run.agent,
            Entry {
                start: run.start,
                len: run.len,
                lamport: run.lamport,
                parents: run.parents.clone(),
                content,
                at,
                covered: if named && !self.covered_unset() {
                    at.get()
                } else {
                    0
                },
            },
        );
    }

    /// Add an entry at the end of its agent's line, with every counter that follows it:
    /// events, changes, the apply order, and the heap estimate (`metering.rs`). The caller
    /// has updated the frontier.
    pub(crate) fn push_entry(&mut self, agent: u64, e: Entry) {
        let (len, start) = (e.len, e.start);
        // the parents on other agents' lines: their changes get a mark (`AgentLog::ext_child`)
        let ext_parents: Vec<RawId> = e
            .parents
            .iter()
            .filter(|p| p.agent != agent)
            .copied()
            .collect();
        let floor_before = self.floor.heap_bytes();
        let revived = if self.agents.contains_key(&agent) {
            None
        } else {
            self.floor.remove(&agent)
        };
        let floor_freed = floor_before.saturating_sub(self.floor.heap_bytes()) as u64;
        let agents_before = self.agents.heap_bytes();
        let new_agent = !self.agents.contains_key(&agent);
        let log = self.agents.entry_or_default(agent);
        if let Some(f) = revived {
            log.stable = f.next;
            log.pfx = Some(Box::new(super::compact::Prefix::of_floor(f)));
            self.heap = self
                .heap
                .saturating_sub(floor_freed)
                .saturating_add(std::mem::size_of::<super::compact::Prefix>() as u64);
        }
        let line_before = if new_agent {
            0
        } else {
            log.entries.heap_bytes() + log.ext.heap_bytes()
        };
        let parent_bytes = super::metering::parents_bytes(&e.parents);
        let pure = start > 0
            && e.parents.len() == 1
            && e.parents.first() == Some(&RawId::new(agent, start - 1));
        if !pure {
            log.ext.push(start);
        }
        // the index of the agents above S: the new change is above S (S holds only held events),
        // so its agent is in, keyed by the new top (one touch: the old key out, the new one in);
        // and W: a new entry is above S (its events are new; S holds only held events)
        let old_top = if log.next_seq() > log.stable {
            super::stable::top_lamport(log)
        } else {
            None
        };
        let top = e.lamport_at(e.end().saturating_sub(1));
        let weight = Graph::change_weight(agent, &e.parents);
        let entry_bytes = super::metering::ckpt_entry_bytes(agent, &e);
        // the agent's change count before this one: its prefix's and its listed ones
        let held = (log.entries.len() as u64).saturating_add(log.prefix().changes);
        let prefix_grew = super::metering::prefix_pairs(held.saturating_add(1))
            .saturating_sub(super::metering::prefix_pairs(held));
        log.entries.push(e);
        self.above_s.touch(agent, old_top, top);
        self.weight_above = self.weight_above.saturating_add(weight);
        let line_after = log.entries.heap_bytes() + log.ext.heap_bytes();
        let order_before = self.order.heap_bytes();
        self.order.push((agent, start));
        let grew = (self.agents.heap_bytes() - agents_before)
            + (line_after - line_before)
            + (self.order.heap_bytes() - order_before);
        self.heap = self.heap.saturating_add(grew as u64 + parent_bytes);
        self.events = self.events.saturating_add(len);
        self.changes = self.changes.saturating_add(1);
        self.ckpt_change_bytes = self.ckpt_change_bytes.saturating_add(entry_bytes);
        self.max_agent = self.max_agent.max(agent);
        self.ckpt_prefix_pairs = self.ckpt_prefix_pairs.saturating_add(prefix_grew);
        for p in ext_parents {
            self.mark_ext_child(p);
        }
    }

    /// Another agent's change names `p`: mark the held change holding it (a parent in a compacted
    /// prefix is in S and gets none), with its heap bytes.
    fn mark_ext_child(&mut self, p: RawId) {
        let Some(log) = self.agents.get_mut(&p.agent) else {
            return;
        };
        let Some(start) = log.entry_of(p.seq).map(|e| e.start) else {
            return;
        };
        let before = log.ext_child_bytes();
        log.mark_ext_child(start);
        let after = log.ext_child_bytes();
        self.heap = self
            .heap
            .saturating_add(after as u64)
            .saturating_sub(before as u64);
    }

    /// A change at position `at` names `p` as a parent: if `p` is the last event of its change
    /// and nothing named it before, that change is covered from `at` on (`Entry::covered`).
    fn cover(&mut self, p: RawId, at: u64) {
        if self.covered_unset() {
            return;
        }
        let Some(log) = self.agents.get(&p.agent) else {
            return;
        };
        let i = log.entries.partition_point(|e| e.start <= p.seq);
        let Some(k) = i.checked_sub(1) else { return };
        let any = false;
        if !log
            .entries
            .get(k)
            .is_some_and(|e| e.covered == 0 && (any || e.end().checked_sub(1) == Some(p.seq)))
        {
            return;
        }
        if let Some(e) = self
            .agents
            .get_mut(&p.agent)
            .and_then(|l| l.entries.get_mut(k))
        {
            e.covered = at;
        }
    }

    /// Outside test builds: `false` (every child is recorded).
    fn covered_unset(&self) -> bool {
        false
    }

    /// The cut's index once the changes at position `at` are in (the frontier updated): the
    /// position's change count and frontier width. Called once per position by `apply_plan`
    /// (a merged update of many changes takes one write), per entry by `restore`.
    pub(crate) fn index_change(&mut self, at: u64) {
        if !self.cut_index_ok {
            return;
        }
        // every change applied so far (`changes`, not `order`'s length: a compaction drops
        // `order` slots, never the count)
        let n = self.changes;
        let w = self.frontier.len() as u64;
        let Some(packed) = super::cut::pack(n, w) else {
            self.cut_index_ok = false;
            return;
        };
        if self.pos_index.is_empty() && self.pos_from == 0 && at > 1 {
            self.pos_from = at - 1;
        }
        let have = self.pos_from.saturating_add(self.pos_index.len() as u64);
        let before = self.pos_index.heap_bytes();
        if at == have.saturating_add(1) {
            self.pos_index.push(packed);
        } else if at == have && have > 0 {
            if let Some(x) = self.pos_index.get_mut(self.pos_index.len() - 1) {
                *x = packed;
            }
        } else {
            self.cut_index_ok = false;
            return;
        }
        let grew = self.pos_index.heap_bytes().saturating_sub(before) as u64;
        self.heap = self.heap.saturating_add(grew);
    }

    /// The graph's canonical state, as bytes: every change's identity, length, lamport and
    /// parents, by agent then seq. Digests (keyed per replica), apply positions (per
    /// replica) and counters are not state.
    pub(crate) fn canonical_state(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for (agent, log) in self.agents.iter() {
            out.extend_from_slice(&agent.to_le_bytes());
            out.extend_from_slice(&(log.entries.len() as u64).to_le_bytes());
            for e in log.entries.iter() {
                for v in [e.start, e.len, e.lamport, e.parents.len() as u64] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for p in &e.parents {
                    out.extend_from_slice(&p.agent.to_le_bytes());
                    out.extend_from_slice(&p.seq.to_le_bytes());
                }
            }
        }
        out
    }

    /// What a store keeps of the graph: every entry with its digest, in apply order (by
    /// position, then lamport within one merged update, which is a causal order: a parent's
    /// lamport is below its child's). A restart rebuilds the graph from it with
    /// [`Graph::restore`].
    pub(crate) fn persisted(&self) -> Vec<(u64, Entry)> {
        let mut out: Vec<(u64, Entry)> = self
            .agents
            .iter()
            .flat_map(|(a, l)| l.entries.iter().map(move |e| (*a, e.clone())))
            .collect();
        out.sort_by_key(|(a, e)| (e.at, e.lamport, *a, e.start));
        out
    }

    /// Rebuild from persisted entries (a stand-in for `Engine::load`'s graph part until the
    /// store records exist), under the key the host passes in (`Config::digest_key`; the
    /// records never hold it).
    /// Entries are re-checked for the structure the graph
    /// relies on; a broken entry is `None` (the load check, `MPCE-E563`).
    pub(crate) fn restore(key: DigestKey, entries: Vec<(u64, Entry)>) -> Option<Graph> {
        Graph::new(key).restore_into(entries)
    }

    /// [`Graph::restore`], saying why it refused ([`RestoreRefused`]).
    pub(crate) fn restore_why(
        key: DigestKey,
        entries: Vec<(u64, Entry)>,
    ) -> Result<Graph, RestoreRefused> {
        let mut hit = false;
        Graph::new(key)
            .restore_checked(entries, None, &mut hit)
            .ok_or(RestoreRefused::of(hit))
    }

    /// [`Graph::restore`] onto this graph (one holding compacted prefixes already,
    /// `compact.rs`). A parent in a prefix deeper than its kept lamports makes the change's
    /// lamport a lower bound only (the checkpoint is the engine's own write).
    pub(crate) fn restore_into(self, entries: Vec<(u64, Entry)>) -> Option<Graph> {
        self.restore_indexed_from(entries, None)
    }

    /// [`Graph::restore_into`], the cut index started at position `from` when `Some` (a compacted
    /// restore: `compact.rs`'s `restore_compacted`, from the compacted prefix's latest position, the
    /// first the d cut can use, `cut.rs`'s `cut_try`): positions below it aren't indexed, the word for
    /// `from` itself is written once every entry at or below it is restored, then one per position.
    /// Entries come in apply-position order (`Store::restore_checkpoint` sorts them).
    pub(crate) fn restore_indexed_from(
        self,
        entries: Vec<(u64, Entry)>,
        from: Option<u64>,
    ) -> Option<Graph> {
        self.restore_checked(entries, from, &mut false)
    }

    pub(crate) fn restore_checked(
        self,
        entries: Vec<(u64, Entry)>,
        from: Option<u64>,
        ceiling: &mut bool,
    ) -> Option<Graph> {
        let mut g = self;
        if let Some(c) = from {
            g.pos_index = crate::cmap::ChunkVec::default();
            g.pos_from = c.saturating_sub(1);
            g.cut_index_ok = true;
        }
        for (agent, mut e) in entries {
            e.covered = 0; // rebuilt below, from the children restored after it
            if !super::valid_agent(agent) || e.len == 0 || e.start != g.next_seq(agent) {
                return None;
            }
            if !e.parents.iter().all(|p| g.has(*p)) {
                return None; // records are in a causal order
            }
            let mut lamport = 0u64;
            let mut unknown = false;
            // a parent compacted below its kept changes: its lamport is at most the prefix's ceiling
            // (lamports rise at least one per seq on an agent's line), so the change's is at most that
            // + 1 (a defence; the load's seal is what covers a forged record)
            let mut ceiling_plus_1 = 0u64;
            for p in &e.parents {
                match g.lamport_of(*p) {
                    Some(l) => lamport = lamport.max(l.checked_add(1)?),
                    None if g.compacted(*p) => {
                        unknown = true;
                        ceiling_plus_1 = ceiling_plus_1.max(g.lamport_ceiling(*p)?.checked_add(1)?);
                    }
                    None => return None,
                }
            }
            if unknown && e.lamport > lamport.max(ceiling_plus_1) && !false {
                *ceiling = true;
                return None;
            }
            if (if unknown {
                e.lamport < lamport.max(1)
            } else {
                lamport != e.lamport
            }) || e.lamport.checked_add(e.len - 1)? > super::COUNTER_MAX
                || e.start.checked_add(e.len - 1)? > super::COUNTER_MAX
            {
                return None;
            }
            if e.start > 0 {
                let pred = RawId::new(agent, e.start - 1);
                let reaches = lp!(
                    StRestoreReaches,
                    super::causal::View::of(&g).reaches(pred, &e.parents)
                )?;
                if !reaches {
                    return None;
                }
            }
            lp_count!(CGraphEntries, 1);
            for p in &e.parents {
                g.frontier.remove(p);
                g.cover(*p, e.at.get());
            }
            g.frontier
                .insert(RawId::new(agent, e.end().checked_sub(1)?));
            if e.at > g.applied {
                g.applied = e.at;
            }
            let at = e.at.get();
            // the word for `from` (every change at or below it restored, so its count and frontier
            // width are F_from's) before the first position past it
            if let Some(c) = from {
                if at > c && g.pos_index.is_empty() {
                    g.index_change(c);
                }
            }
            g.push_entry(agent, e);
            if from.is_none_or(|c| at >= c) {
                g.index_change(at);
            }
        }
        if let Some(c) = from {
            if g.pos_index.is_empty() {
                g.index_change(c);
            }
        }
        Some(g)
    }
}
