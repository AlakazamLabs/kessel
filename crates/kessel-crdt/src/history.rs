//! History reads: change shapes and changed ranges.
//!
//! The engine doesn't
//! do I/O: the host hands it a [`RecordSource`] over the document's records in its store.

use crate::change::{Applied, ChangeId, ChangeMeta, GroupId};
use crate::codec::format::RecordIndex;
use crate::ApplyPos;

/// How many runs the parts forms (`Engine::encode_state_parts_from`, `Engine::encode_diff_parts_from` with `unstable-multi-writer`,
/// and any sync layer that cuts a catch-up in parts by this name) put in one part. A settle's and a walk's
/// cost follows the part's runs, not its bytes or segments, so this keeps one part's apply short. A run is
/// never split, so no part goes over it.
///
/// **An encoder's limit.** Nothing a decoder or a door checks reads it: a part over it from an older
/// encoder applies and reloads, within `Limits::events_per_update`. A host may limit further what it takes
/// from a client; that limit is the host's.
pub const PART_RUNS: u64 = 2_048;

/// The host's store, as the engine reads it: a document's records by index.
///
/// The engine reads whatever sequence it is given and never assumes a policy.
///
/// The host implements it. A method added to it later has a default body, so an implementation
/// outside the crate keeps compiling.
pub trait RecordSource {
    /// How many records the document has.
    fn len(&self) -> u64;

    /// Their total size in bytes, without reading them: what `Engine::estimate_load` sizes
    /// a load from.
    fn byte_len(&self) -> u64;

    /// Whether it has none.
    fn is_empty(&self) -> bool;

    /// Record `at`'s bytes, or `None` past the end.
    fn read(&self, at: RecordIndex) -> Option<Vec<u8>>;

    /// Record `at`'s bytes, LENT when the source holds
    /// them in memory, else owned; `None` past the end. A load holds record 1 while it builds the
    /// document from it: a source that lends it spares that copy. This default reads the record
    /// ([`RecordSource::read`]); a source holding its records may override it,
    /// and must give the same bytes.
    fn read_cow(&self, at: RecordIndex) -> Option<std::borrow::Cow<'_, [u8]>> {
        self.read(at).map(std::borrow::Cow::Owned)
    }

    /// Record `at`'s size in bytes; `None` past the end. What
    /// `Engine::check_update` (with `unstable-multi-writer`) measures against its recompute bound before it reads a record. This
    /// default reads the record, O(its bytes); a host may override it in O(1), and must give the same
    /// answer.
    fn record_len(&self, at: RecordIndex) -> Option<u64> {
        self.read(at).map(|e| e.len() as u64)
    }

    /// Record `at`'s CRC-32C as stored: its last four bytes, little-endian;
    /// `None` past the end, or for an entry shorter than that. This default reads the record, O(its
    /// bytes); a host may override it in O(1) by reading only those four bytes, and must give the
    /// same answer. Since the re-seal `Engine::adopt_cut` reads the records
    /// it keeps instead, and no engine call uses this.
    #[deprecated(
        note = "the engine no longer calls it: since the cut re-seal, adopt_cut reads the records it keeps"
    )]
    fn checksum(&self, at: RecordIndex) -> Option<u32> {
        let entry = self.read(at)?;
        let tail = entry.get(entry.len().checked_sub(4)?..)?;
        Some(u32::from_le_bytes(tail.try_into().ok()?))
    }
}

/// A digest a `Cut` carries: the change's `(agent, first seq)`, and its digest (`None`: erased).
pub(crate) type CutDigest = ((u64, u64), Option<[u8; 32]>);

/// A document's cut, made by [`crate::api::Engine::cut`] on a `fork(None)`:
/// the new store's first records and what [`crate::api::Engine::adopt_cut`] needs to take it.
///
/// **In memory only.** It is never serialised and doesn't survive a restart: a loaded document
/// has another replica, so a cut from before it is `MPCE-E188`. After a crash the host just
/// loads the store: either generation holds the same changes.
#[non_exhaustive]
pub struct Cut {
    pub(crate) records: Vec<crate::Canonical>,
    pub(crate) at: ApplyPos,
    /// Index entries of `records`, one each.
    pub(crate) kept: Vec<crate::store::Kept>,
    /// The root names those entries share: every text root's, as the checkpoint names them all.
    pub(crate) names: crate::store::RootNames,
    /// The digests this fork still owed, which `records` holds now and the old records won't: the
    /// adopting document keeps them, so nothing at or below a cut ever owes a digest.
    pub(crate) settled: Vec<CutDigest>,
    /// The fork's count of runs taken: what an adoption marks as settled.
    pub(crate) runs_taken: u64,
    /// `None` when the document cut isn't an unchanged `fork(None)`: no document adopts it.
    pub(crate) proof: Option<crate::store::ForkProof>,
    pub(crate) header: crate::codec::format::StoreHeader,
    /// The records the checkpoint takes: record 1 and its parts.
    pub(crate) ckpt_records: u64,
    /// The index of the S record the cut keeps after its checkpoint's records (0: none).
    pub(crate) s_record: u64,
    /// The index, in the OLD generation, of the S record the cut's copy stands for: the fork's latest
    /// (0: none). A kept stamped log record naming it is re-sealed naming `s_record`.
    pub(crate) s_from: u64,
    pub(crate) doc_bytes: (u64, u64),
    /// The work units single-replica mode's compaction of this cut spent: see
    /// [`Cut::compaction_units`].
    pub(crate) compaction_units: u64,
    /// In single-replica mode a
    /// load of this cut's own records (its graph and text roots), which `adopt_cut` installs on the
    /// live document at an idle adopt. In memory only.
    pub(crate) compacted: Option<Box<crate::engine::Retained>>,
    /// The live document's state an idle adopt replaced, held here so the host drops it with
    /// the `Cut`, off the edit path. In memory only.
    pub(crate) retired: Option<Box<crate::engine::Retained>>,
}

impl Cut {
    /// The work units this cut's compaction spent: in single-replica mode a cut compacts a copy of
    /// the document (its checkpoint is the compacted form), and this is that work. A unit is the
    /// engine's work currency, the one
    /// [`crate::meter::Meter::work_units`] and [`crate::meter::Meter::maintenance_units`] count
    /// in (the per-change charge of each change compacted), NOT time: to estimate time, multiply
    /// by the measured ns per unit on the reference CPU.
    /// 0 outside the mode, and when nothing was left to compact. `adopt_cut` adds it to the
    /// adopting document's [`crate::meter::Meter::checkpoint_compaction_units`].
    pub fn compaction_units(&self) -> u64 {
        self.compaction_units
    }

    /// The new store's first records, in order: the header, the sealed checkpoint (record 1 and its
    /// parts) and, in a stamped-log store whose S is set, the S record (the fork's latest S).
    /// The document's records after [`Cut::at`] follow them, re-sealed for their new indices:
    /// [`CutAdopted::resealed`].
    ///
    /// `Some` for every cut: [`crate::api::Engine::cut`] is the only maker, and it always holds the
    /// records. They stay readable after [`crate::api::Engine::adopt_cut`], which doesn't take them. The
    /// host's order ([`crate::api::Engine::adopt_cut`]'s flow): adopt, write these
    /// records, then the re-sealed ones, then every later record, make all of it durable, and only
    /// then switch generations, the store moving to the new one as one atomic step (that flow's
    /// steps 4 and 5); drop the `Cut` after. `None` is kept for a cut streamed to a sink
    /// (not built yet), whose records are the ones the sink took; until then no cut is records-less.
    pub fn records(&self) -> Option<&[crate::Canonical]> {
        Some(&self.records)
    }

    /// The position the cut stands for: the new store's history base.
    pub fn at(&self) -> ApplyPos {
        self.at
    }
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for Cut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cut")
            .field("at", &self.at)
            .field("records", &self.records.len())
            .finish_non_exhaustive()
    }
}

/// What [`crate::api::Engine::settle_digests`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Settled {
    /// Changes whose owed digest it computed or read.
    pub changes: u64,
    /// The work units spent, metered as new changes, on `Meter::maintenance_units`.
    pub work_units: u64,
}

/// What [`crate::api::Engine::adopt_cut`]
/// did to the store's index, and the records the host still has to write: the new generation is
/// [`Cut::records`] then [`CutAdopted::resealed`], in order, then every record the document takes
/// after the adoption, and the store moves to it as one atomic step (the flow's steps 4 and 5).
/// Dropping it unwritten leaves a document whose store doesn't exist.
#[derive(PartialEq, Eq)]
#[non_exhaustive]
#[must_use = "the re-sealed records are the new generation's: write them after the cut's records, make them durable, then switch"]
pub struct CutAdopted {
    /// The records the cut replaced (everything up to its position).
    pub dropped_records: u64,
    /// The records kept after it (taken since the fork), now at new indices.
    pub kept_records: u64,
    /// Those records, in order, re-sealed for their new indices under the new generation's chain
    /// (each verified first under the old one). `kept_records` of them.
    pub resealed: Vec<crate::Canonical>,
    /// The store switch this adoption opened: release it with `Engine::generation_switched` once the new generation is switched in.
    pub switch: crate::erase::SwitchPending,
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for CutAdopted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CutAdopted")
            .field("dropped_records", &self.dropped_records)
            .field("kept_records", &self.kept_records)
            .field("resealed", &self.resealed.len())
            .field("switch", &self.switch)
            .finish()
    }
}

/// One past change as recorded: enough for the host to revert it, report it
/// (`events_since`) or rebuild its subscribers' events.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangeShape {
    /// Its identities (one per author's change in a merged update).
    pub ids: Vec<ChangeId>,
    /// Where it sits in this replica's apply order.
    pub at: ApplyPos,
    /// What it did, as applied then: hunks in the coordinates of the text just before it,
    /// with element identities; list and map ops with their writes.
    pub applied: Vec<Applied>,
    /// The scalars each text hunk deleted, from history, in hunk order (`None` where a
    /// purge erased them).
    pub deleted_text: Vec<Option<String>>,
    /// The host's metadata.
    pub meta: ChangeMeta,
    /// The undo group.
    pub group: Option<GroupId>,
}
