//! Edits, change identity, provenance stamps and the applied-change stream.

use crate::structured::{ListApplied, ListOp, MapApplied, MapOp};
use crate::text::{AppliedHunk, Hunk};
use crate::{AgentId, ApplyPos, Canonical, EventId, IdRun};

/// One root's edit, as data.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Edit {
    /// Replace ranges of a text root: sorted, non-overlapping hunks against its current
    /// text, in UTF-8 byte offsets on scalar boundaries.
    Text {
        /// The root.
        root: String,
        /// The hunks.
        hunks: Vec<Hunk>,
    },
    /// Ops on a movable list root, applied in order.
    #[doc(hidden)]
    List {
        /// The root.
        root: String,
        /// The ops.
        ops: Vec<ListOp>,
    },
    /// Ops on a map root, applied in order.
    #[doc(hidden)]
    Map {
        /// The root.
        root: String,
        /// The ops.
        ops: Vec<MapOp>,
    },
}

/// A host's undo-group token: the engine records it with the change and never
/// merges, splits or interprets groups itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GroupId(pub u64);

/// Opaque host tags kept with a change, at most 256 bytes: a batch ID, a kind
/// tag. The engine stores them in the change's `ChangeMeta` section and returns them with the
/// change's shape; it never reads them. Purge reaches them.
///
/// **No personal data:** no participant ID, name, surface, timestamp or path.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct ChangeMeta(pub Vec<u8>);

/// Provenance a host stamps on what an undo, redo or revert writes. **Only the local host
/// stamps it**, through `Engine::edit_as`; an
/// admitted update carrying provenance is refused (`MPCE-E184`,
/// `sec.client_provenance_refused`). It is covered by the event digest and survives
/// compaction and checkpoints. Path-compressed: it names the original, never a chain.
///
/// This is the engine's record of provenance. It does not require the host to drop its own
/// provenance rows or revert records; a property test checks the two agree.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Restores {
    /// Text inserted by hunk `hunk` of edit `edit` puts back the elements of these runs,
    /// scalar for scalar (`restores_root`).
    TextRoots {
        /// Index into the change's edits.
        edit: usize,
        /// Index into that edit's hunks.
        hunk: usize,
        /// The restored elements' roots, covering the hunk's inserted scalars exactly.
        roots: Vec<IdRun>,
    },
    /// Op `op` of edit `edit` (a list or map op) puts back write `write` on the facet it
    /// writes (`restores_write`).
    Write {
        /// Index into the change's edits.
        edit: usize,
        /// Index into that edit's ops.
        op: usize,
        /// The original write.
        write: EventId,
    },
}

/// How a local change is made.
///
/// `#[non_exhaustive]`: built from `EditOptions::default()` (an ordinary edit) and the
/// `with_*` setters, so an option added later never breaks a host's build.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct EditOptions {
    /// The undo group.
    pub group: Option<GroupId>,
    /// Host metadata kept with the change.
    pub meta: ChangeMeta,
    /// Provenance stamps; empty for an ordinary edit.
    pub restores: Vec<Restores>,
}

impl EditOptions {
    /// With this undo group (`None`: none).
    pub fn with_group(mut self, group: Option<GroupId>) -> Self {
        self.group = group;
        self
    }

    /// With this host metadata.
    pub fn with_meta(mut self, meta: ChangeMeta) -> Self {
        self.meta = meta;
        self
    }

    /// With exactly these provenance stamps.
    pub fn with_restores(mut self, restores: Vec<Restores>) -> Self {
        self.restores = restores;
        self
    }

    /// With `restore` appended to the provenance stamps.
    pub fn with_restore(mut self, restore: Restores) -> Self {
        self.restores.push(restore);
        self
    }
}

/// A change's stable identity: its agent and the seq range its events take.
/// The events of one change are consecutive seqs of one agent, so "change C" and "the
/// elements C inserted" are both answered by ID arithmetic, never by a lookup over history.
/// Persisted with the event graph; it outlives every session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChangeId {
    /// The author.
    pub agent: AgentId,
    /// The seqs: `run.start.agent == agent`.
    pub run: IdRun,
}

/// What one change did to one root, in apply order.
///
/// **Deterministic across replicas:** two replicas at the same version that apply the same
/// update report equal streams (write identities included).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Applied {
    /// A text root: canonical hunks with element identities.
    Text {
        /// The root.
        root: String,
        /// The hunks as applied.
        hunks: Vec<AppliedHunk>,
    },
    /// A movable list root.
    #[doc(hidden)]
    List {
        /// The root.
        root: String,
        /// The ops as applied.
        ops: Vec<ListApplied>,
    },
    /// A map root.
    #[doc(hidden)]
    Map {
        /// The root.
        root: String,
        /// The ops as applied.
        ops: Vec<MapApplied>,
    },
}

/// A change as made or applied: what to broadcast and store, and what it did.
///
/// `#[non_exhaustive]`: made only by the engine.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    /// Its identities: empty when it wrote nothing (every op a no-op). A merged update may
    /// hold several authors' changes: one entry each, in apply order.
    pub ids: Vec<ChangeId>,
    /// Where it sits in this document's apply order: strictly greater than every earlier
    /// change's, and never renumbered (see [`ApplyPos`]). `ApplyPos::ZERO` means nothing has
    /// been applied, so the first change takes 1. A call that adds nothing (every event known,
    /// every op a no-op) takes **no** position: its `ids` are empty and `at` is the last
    /// position taken (`ReadText::applied_through`), not a new one.
    pub at: ApplyPos,
    /// The canonical update to relay and the record bytes to append to the store; `None`
    /// when nothing was written. Both are the engine's own encodings.
    pub update: Option<Canonical>,
    /// The record to append to the store, `None` when nothing was written.
    pub record: Option<Canonical>,
    /// Single-replica mode only (`Config::single_replica`): the S record this change took right
    /// after its own records (S moved to the head). The host writes it right after `record` (a
    /// purge's: after `Purged::rewrite`, its marker included), in the same transaction. `None`
    /// when nothing was written, or outside the mode.
    pub stable_record: Option<Canonical>,
    /// What it did, root by root, in apply order. With `unstable-multi-writer`, empty from
    /// `Engine::apply_without_hunks` (hunks on request): every other field is what `Engine::apply` gives.
    pub applied: Vec<Applied>,
    /// The group it belongs to, as given.
    pub group: Option<GroupId>,
    /// The work units this call spent, so a host charges its per-principal
    /// budget per call without diffing two meters. For an applied update: its units on the
    /// update's own bytes, and the placement walk. So it isn't `Meter::work_units`' delta, which is
    /// taken on the record's bytes and has no placement walk (`graph::work`'s note). It covers only
    /// work that is the same on every replica holding the same state: a digest this replica owes
    /// itself and recomputes for a resend is its upkeep (`Meter::maintenance_units`), never here.
    ///
    /// The placement walk counted here is the walk **as it ran** (metered): a
    /// function of the logical state, so equal on replicas in one logical state
    /// (plain or compacting); replicas that hold different concurrent changes may report different
    /// `work_units` (one holding concurrent siblings at a placement point walks more). It never
    /// feeds a verdict: the up-front bound (`place_seg_bound` per insert segment)
    /// judges `MPCE-E960`. Hosts use it for rate limiting only.
    pub work_units: u64,
    /// The merge-only runs among `ids`, in `ids`' order.
    pub(crate) merges: Vec<ChangeId>,
    /// The peer-misbehaviour signals the update's check raised ([`crate::signal`]): what this replica could tell about the sender beyond the verdict (a resend
    /// below S that differs from the held run), for the host's own policy on the connection the update
    /// came from. Not a verdict and never state: another replica may raise others for the same bytes.
    /// Empty for a local edit and a purge, so always empty without `unstable-multi-writer`.
    pub peer_signals: Vec<crate::signal::PeerSignal>,
    /// The relay parts of a change cut into several, in order; EMPTY when the change is one frame,
    /// which is then `update` itself (no copy of it). Read through [`Change::parts`].
    pub(crate) split_parts: Vec<Canonical>,
}

impl Change {
    /// The runs that carry ops: `ids` without the merge-only runs, in `ids`' order. For a local
    /// edit, the edit's own run.
    pub fn edit_ids(&self) -> Vec<ChangeId> {
        self.ids
            .iter()
            .filter(|c| !self.merges.contains(c))
            .copied()
            .collect()
    }

    /// The merge-only runs among `ids`: those folding a frontier wider than
    /// `Limits::parents_per_event`, in `ids`' order. Empty when nothing was folded.
    pub fn merge_ids(&self) -> &[ChangeId] {
        &self.merges
    }

    /// The frames to relay to peers, in order, each within the door's placement bound:
    /// `[update]` when the change fits one frame (the same bytes, borrowed); a local edit too large for one is cut into
    /// several changes (`ids`), relayed as these parts, while `update` stays the whole change as
    /// one frame for the host's own log. Empty exactly when `update` is `None`. A host sends these
    /// to peers, never `update` once there are several.
    pub fn parts(&self) -> &[Canonical] {
        if self.split_parts.is_empty() {
            self.update.as_slice()
        } else {
            &self.split_parts
        }
    }
}

/// A fold planned on a document (`Doc::plan_fold`): the merge runs of one
/// agent that bring a frontier wider than `Limits::parents_per_event` down to at most that many
/// parents, and the parents and lamport a run of that agent's (or, for a daemon's re-base, a run
/// carried in the same update) then takes. The merges and that run travel in **one update**
/// (`MPCE-E995` refuses a merge no other run of its update names). A fold used after other
/// updates were applied is an honest concurrent change; one used after its own agent wrote
/// overlaps that agent's seqs (`MPCE-E178`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fold {
    /// The merge runs, in seq order (each one seq, a single `Segment::Merge`, ≥ 2 parents).
    pub merges: Vec<crate::codec::EventRun>,
    /// The parents of the run that follows (strictly ascending, at most `parents_per_event`).
    pub parents: Vec<crate::codec::id::EventId>,
    /// That run's first lamport.
    pub lamport: crate::codec::id::Lamport,
    /// The frontier it was planned on (a debug aid, not behaviour).
    pub(crate) planned_at: Vec<crate::codec::id::EventId>,
}
