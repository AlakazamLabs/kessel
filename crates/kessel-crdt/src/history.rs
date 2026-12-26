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
    ///
    /// The read has no error: a host whose store read fails gives `None` for a record it holds.
    /// The engine then refuses as for a record that is missing: `MPCE-E561` from a load or a
    /// catch-up, `MPCE-E1084` (`CutReadbackReason::Load`) from a staged read-back. The host checks
    /// its own store first, and once it reads cleanly retries the step.
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "An archive purge stays hidden meanwhile, is never erased, and finishes when it is",
        doc = "resumed."
    )]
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

/// A borrowed source is a source: [`CutJob::build`] takes its old generation by
/// value, and a host that keeps its source passes `&source`. Every method forwards; the
/// deprecated `checksum` keeps its default, which reads through the forwarded `read`.
impl<T: RecordSource + ?Sized> RecordSource for &T {
    fn len(&self) -> u64 {
        (**self).len()
    }

    fn byte_len(&self) -> u64 {
        (**self).byte_len()
    }

    fn is_empty(&self) -> bool {
        (**self).is_empty()
    }

    fn read(&self, at: RecordIndex) -> Option<Vec<u8>> {
        (**self).read(at)
    }

    fn read_cow(&self, at: RecordIndex) -> Option<std::borrow::Cow<'_, [u8]>> {
        (**self).read_cow(at)
    }

    fn record_len(&self, at: RecordIndex) -> Option<u64> {
        (**self).record_len(at)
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
    /// The records this cut drops, sealed for the history archive, on a store that keeps one
    /// (`None` on any other).
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) archive_segment: Option<crate::archive::SealedCut>,
    /// On a store that keeps a history archive: the new record 1's ceiling, its size with the room
    /// its purges may need (`store::purge_room`), which the adoption holds against its limit.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) ckpt_ceiling: Option<u64>,
    /// What that store had taken when the cut was made (`store::purge_room::Grown`): the adoption
    /// keeps what it took since.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) ckpt_grown: crate::store::purge_room::Grown,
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

    /// On a store that keeps a history archive: the records this cut drops, sealed in pieces for
    /// their places in it (`None` on any other store). [`Cut::records`]' record 0 already names
    /// them, so the host makes every piece durable BEFORE it switches to the new generation
    /// ([`crate::archive::SealedCut::append_to`], or piece by piece): until the switch they don't
    /// count, and an open takes them back. Nothing else may be written to the archive between this
    /// cut and the switch, and a cut that isn't adopted has its pieces taken back first.
    #[cfg(feature = "unstable-history-archive")]
    pub fn archive_segment(&self) -> Option<&crate::archive::SealedCut> {
        self.archive_segment.as_ref()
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

/// The shared cancellation flag of an in-flight Swap build, staged read-back or catch-up: the
/// host keeps one clone and hands the job another. Each of them
/// polls it between its steps and, cancelled, exits with `Refusal::CutCancelled`
/// (`MPCE-E1082`), dropping its copy. A purge cancels the build, waits for it to exit, and only
/// then erases.
#[derive(Clone, Debug, Default)]
pub struct CutCancel(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl CutCancel {
    /// A flag not yet cancelled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cancel every job holding a clone of this flag. It stays cancelled.
    pub fn cancel(&self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether [`CutCancel::cancel`] was called on any clone.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }

    /// `Refusal::CutCancelled` once cancelled: a job's poll.
    pub(crate) fn poll(&self) -> Result<(), crate::refusal::Refusal> {
        if self.is_cancelled() {
            Err(crate::refusal::Refusal::CutCancelled)
        } else {
            Ok(())
        }
    }
}

pub(crate) const CANCEL_POLL_STRIDE: u64 = 1_024;

/// Which walk a stride poll ticks ([`stride_tick`]): the cancel rows' hook names the one it
/// cancels in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CancelWalk {
    /// The cut-state digest's walk (`Doc::cut_state_digest_inner`).
    Digest,
    /// A load's record loop (the store's first pass, `store::load_secret_kept`).
    LoadRecords,
    /// A load's checkpoint stream (the text runs streamed from record 1,
    /// `Doc::texts_from_stream`; a checkpoint decoded whole, `Doc::texts_from_checkpoint_s`).
    LoadCheckpoint,
    /// The build's compaction of its pre-encode copy (the text collapse's runs,
    /// `Doc::sr_compacted` from `Doc::swap_pre_encode`).
    Compaction,
    /// The build's encoding of its base records (the runs written: the streamed writer's feed,
    /// or the struct writer's export, from `Doc::swap_encode`).
    Encode,
    /// The build's read of the owed digests from the old generation (one iteration a record,
    /// `Store::all_owed_polled`; read-only).
    AllOwed,
    /// The build's settle of the owed digests on its pre-encode copy (one iteration a digest,
    /// `Doc::sr_compacted` and `Doc::swap_pre_encode_mw`).
    SettleOwed,
    /// The build's single-writer S step on its pre-encode copy: the advance's pieces and the
    /// graph's compaction (`Graph::commit_stable_polled`).
    CommitStable,
    /// A load's decode of record 1 in its first pass (`ckpt_stream::validate_entry_polled`):
    /// one iteration a poll of the codec's (every 1,024 runs, every 64 KiB of its checksum).
    LoadDecode,
    /// A load's MAC check of record 1 in its first pass (`Store::verify_mac_polled`): one
    /// iteration a 64 KiB chunk of the bytes the MAC covers.
    LoadMac,
    /// The build's multi-writer target-S compaction of its pre-encode copy's graph
    /// (`Graph::commit_compact_to_s`).
    CompactToS,
}

/// One iteration of a walk polled every [`CANCEL_POLL_STRIDE`]: `n` is the walk's iteration
/// count, polled at its first iteration and every stride after (`MPCE-E1082` once cancelled).
/// With no cancel it does nothing. The one stride poll every walk shares.
#[inline]
pub(crate) fn stride_tick(
    cancel: Option<&CutCancel>,
    n: &mut u64,
    _walk: CancelWalk,
) -> Result<(), crate::refusal::Refusal> {
    let Some(c) = cancel else {
        return Ok(());
    };
    let k = *n;
    *n = k.wrapping_add(1);
    if k.is_multiple_of(CANCEL_POLL_STRIDE) {
        seen_poll(c.poll(), _walk)
    } else {
        Ok(())
    }
}

/// One step of a walk whose every step is long enough to be polled itself (a 64 KiB chunk, or
/// a poll the codec asks for): `MPCE-E1082` once cancelled. With no cancel it does nothing.
#[inline]
pub(crate) fn step_poll(
    cancel: Option<&CutCancel>,
    _walk: CancelWalk,
) -> Result<(), crate::refusal::Refusal> {
    let Some(c) = cancel else {
        return Ok(());
    };
    seen_poll(c.poll(), _walk)
}

/// A poll's result, unchanged (test builds count it in the stride rows first).
#[inline]
fn seen_poll(
    r: Result<(), crate::refusal::Refusal>,
    _walk: CancelWalk,
) -> Result<(), crate::refusal::Refusal> {
    r
}

/// The Swap's Stage A snapshot, made by
/// [`crate::api::Engine::prepare_cut`] under the document's lock in O(1): an owned, `Send`
/// copy of the document that shares its persistent state (the copy-on-write twin), the
/// position it stands for and the store's record count then. Typing goes on on the document;
/// [`CutJob::build`] runs off the edit path, holding no lock.
#[non_exhaustive]
#[must_use = "run CutJob::build off-thread or drop off the edit path"]
pub struct CutJob {
    /// The copy-on-write twin of the document at [`CutJob::at`].
    pub(crate) doc: crate::engine::Doc,
    pub(crate) at: ApplyPos,
    /// The store's index commit then, over those records.
    pub(crate) commit: [u8; 32],
    /// The document's records when the job was made: what the build reads of the old generation.
    pub(crate) records: u64,
}

impl CutJob {
    /// The position the job stands for: the new generation's history base.
    pub fn at(&self) -> ApplyPos {
        self.at
    }

    /// The old generation's records when the job was made (records `0..` this): the ones the
    /// build reads, and the ones a later catch-up starts after.
    pub fn snapshot_record_count(&self) -> u64 {
        self.records
    }

    /// Stage B, off the edit path with no lock held: reads what the cut owes from
    /// `old_generation` (the owed digests; with the history archive, the records the cut drops)
    /// and drops it at once, BEFORE compacting and encoding, so a host read snapshot closes
    /// early; compacts the copy to its S (single-replica mode: the copy `Engine::cut` encodes
    /// there); encodes and seals the new generation's base records; takes the pre-encode copy's
    /// cut-state digest, version and applied position; and drops the pre-encode copy before it
    /// returns. `cancel` is polled between the steps: once cancelled, `MPCE-E1082`
    /// (`Refusal::CutCancelled`) and nothing is kept.
    ///
    /// `old_generation` is the document's store as it was when [`crate::api::Engine::prepare_cut`]
    /// ran, its first [`CutJob::snapshot_record_count`] records held stable (the host may append
    /// after them meanwhile; they aren't read). A host keeping its source passes `&source`.
    ///
    /// A multi-writer document's copy is compacted to its current S before the encoding (the
    /// target-S compaction: every change wholly in S, whatever the compaction switch).
    pub fn build<R: RecordSource>(
        self,
        old_generation: R,
        cancel: &CutCancel,
    ) -> Result<EncodedCut, crate::refusal::Refusal> {
        crate::engine::Doc::swap_build(self, old_generation, cancel)
    }
}

// no document content
impl std::fmt::Debug for CutJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CutJob")
            .field("at", &self.at)
            .field("records", &self.records)
            .finish_non_exhaustive()
    }
}

/// The Swap's Stage B output: the sealed base records of the new
/// generation and the pre-encode copy's fingerprint. The pre-encode copy is already dropped.
#[non_exhaustive]
#[must_use = "pre-write base_records() to gen + 1, then check the staged bytes"]
pub struct EncodedCut {
    /// The cut, its records the new generation's base.
    pub(crate) cut: Cut,
    /// The old generation's index commit over them, as the job snapshot it.
    pub(crate) commit: [u8; 32],
    /// The old generation's records the job stood on.
    pub(crate) records: u64,
    pub(crate) pre_cut_digest: [u8; 32],
    /// The pre-encode copy's version and applied position: what the staged read-back compares.
    pub(crate) pre_version: crate::Version,
    pub(crate) pre_applied: ApplyPos,
    /// The old generation's chain, the build's copy: what a catch-up verifies old records with.
    pub(crate) old_chain: crate::store::SwapChain,
    /// What the staged generation is loaded with: the document's schema and configuration.
    pub(crate) schema: crate::schema::Schema,
    pub(crate) config: crate::Config,
}

impl EncodedCut {
    /// The new generation's first records, in order (records `0..=m`): the header, the sealed
    /// checkpoint (record 1 and its parts) and, in a stamped-log store whose S is set, the S
    /// record. The host pre-writes them to the new generation.
    pub fn base_records(&self) -> &[crate::Canonical] {
        &self.cut.records
    }

    /// The position the cut stands for: the new generation's history base.
    pub fn at(&self) -> ApplyPos {
        self.cut.at
    }

    /// The old generation's records the build stood on ([`CutJob::snapshot_record_count`]).
    pub fn snapshot_record_count(&self) -> u64 {
        self.records
    }

    /// The new generation's next record index: one past [`EncodedCut::base_records`].
    pub fn next_record_index(&self) -> RecordIndex {
        RecordIndex(self.cut.records.len() as u64)
    }

    /// The pre-encode copy's cut-state digest: what the staged generation's load must give.
    ///
    /// **In-process only.** It feeds values through their derived [`Hash`](std::hash::Hash),
    /// which is not a stable encoding (native-endian integers, `usize` lengths that are 32 bits
    /// on wasm, standard-library impls that may change between compiler versions). Compare it
    /// only with another digest from the same binary in the same process. Never store it in a
    /// record, send it on the wire, or compare it between two builds or machines (a server and a
    /// client, an N-1 check): that needs an explicit byte encoding (fixed-width little-endian,
    /// explicit lengths) first.
    pub fn pre_cut_digest(&self) -> [u8; 32] {
        self.pre_cut_digest
    }

    /// The work units the build's compaction spent ([`Cut::compaction_units`]).
    pub fn compaction_units(&self) -> u64 {
        self.cut.compaction_units
    }

    /// On a store that keeps a history archive: the records this cut drops, sealed in pieces
    /// for their places in it ([`Cut::archive_segment`]); `None` on any other store.
    #[cfg(feature = "unstable-history-archive")]
    pub fn archive_segment(&self) -> Option<&crate::archive::SealedCut> {
        self.cut.archive_segment.as_ref()
    }

    /// Stage B', the staged read-back, off the edit path with no lock
    /// held: loads the new generation from the bytes the host staged at `gen + 1` (`staged`:
    /// [`EncodedCut::base_records`] as the host's store gives them back, never memory) and
    /// checks that the loaded document's cut-state digest, version and applied position are the
    /// pre-encode copy's ([`EncodedCut::pre_cut_digest`]). The loaded document, proven to load
    /// cleanly from the staged bytes, is the one the Swap goes on with: [`BuiltCut`]. `staged` is
    /// dropped before it returns, and so are the base records once they loaded (the build holds
    /// none: the catch-ups and the stage read none of them).
    ///
    /// Refuses `MPCE-E1084` (`Refusal::CutReadbackFailed`: the staged generation doesn't load,
    /// loads with S behind its head, or loads to another state; a fault to report, never
    /// retried) and `MPCE-E1082` (cancelled). Either way nothing is switched: the host discards
    /// the staged generation and keeps the old one.
    pub fn verify_staged<R: RecordSource>(
        self,
        staged: R,
        cancel: &CutCancel,
    ) -> Result<BuiltCut, crate::refusal::Refusal> {
        crate::engine::Doc::swap_verify(self, staged, cancel)
    }
}

/// The largest catch-up delta [`crate::api::Engine::stage_cut`] applies under the document's
/// lock: more is `MPCE-E1085` (`Refusal::CutDeltaTooLarge`), and the host runs another
/// [`BuiltCut::catch_up`] first.
pub const SMALL_DELTA_THRESHOLD: u64 = 16;

/// The catch-up rounds a host runs before it paces or abandons a cut.
pub const MAX_CATCHUP_ROUNDS: u32 = 3;

/// The most changes above S [`crate::api::Engine::stage_cut`] accepts when it has a delta to
/// apply: more is `MPCE-E1086` (`Refusal::CutSwapDeferred`), counted
/// on `Meter::cut_swap_deferrals`. An idle stage (no delta) swaps whatever lies above S.
pub const SWAP_STAGE_C_MAX_ABOVE_S: u64 = 15_000;

/// One catch-up round's records ([`BuiltCut::catch_up`]): the old generation's records typed
/// since the last round, re-sealed for the new generation from [`CutDeltaBatch::start_index`]
/// on. The host pre-writes them to `gen + 1` before the next round or the stage.
#[non_exhaustive]
#[must_use = "pre-write records at gen + 1 starting at start_index before the next round or stage_cut"]
#[derive(PartialEq, Eq)]
pub struct CutDeltaBatch {
    /// The new generation's index of the first record.
    pub start_index: RecordIndex,
    /// The re-sealed records, in order.
    pub records: Vec<crate::Canonical>,
    /// The old generation's records the build covers after this round (records `0..` this).
    pub covered_old_records: u64,
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for CutDeltaBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CutDeltaBatch")
            .field("start_index", &self.start_index)
            .field("records", &self.records.len())
            .field("covered_old_records", &self.covered_old_records)
            .finish()
    }
}

/// A catch-up record's old index, checksum and kind: what Stage C checks against the live index.
pub(crate) type CaughtEntry = (u64, u32, crate::store::KeptKind);

/// The Swap replay's stashed content digests ([`BuiltCut`]'s `replayed_digests`): a replayed
/// change's run (agent, start seq) to its keyed content digest.
pub(crate) type ReplayedDigests = std::collections::BTreeMap<(u64, u64), [u8; 32]>;

/// The Swap's read-back-verified cut, made only by
/// [`EncodedCut::verify_staged`]: the document loaded from the staged generation, which
/// catch-up rounds bring up to the old generation's latest records, and
/// [`crate::api::Engine::stage_cut`] installs. A refused stage takes nothing from it, so the
/// host can run another catch-up or retry. A stage that succeeds moves the replaced live state
/// into it, so dropping it off the edit path frees that; it is spent then (`MPCE-E188` on reuse).
#[non_exhaustive]
#[must_use = "catch up remaining deltas (> 16), install with Engine::stage_cut, then drop off the edit path"]
pub struct BuiltCut {
    pub(crate) cut: Cut,
    /// The loaded document: the staged generation's, then each catch-up round's.
    pub(crate) doc: Option<Box<crate::engine::Doc>>,
    /// The loaded document's replay frame: S's marks and the S record it
    /// stands at, carried from record to record as `Doc::load`'s replay carries them.
    pub(crate) frame: Vec<(u64, u64)>,
    pub(crate) frame_at: u64,
    /// The old generation's records the build covers.
    pub(crate) covered: u64,
    pub(crate) rounds: u32,
    /// Every catch-up record so far, re-sealed, in the new generation's order.
    pub(crate) resealed: Vec<crate::Canonical>,
    /// The old generation's index commit over the records the build covers: the job's snapshot,
    /// stepped by each caught-up record, carried on only when a round
    /// succeeds. The stage steps it over the delta and compares it with the live index's.
    pub(crate) commit: [u8; 32],
    /// Each catch-up record's old index, checksum and kind: read only when the commits differ, to
    /// name the record (`MPCE-E563`).
    pub(crate) caught: Vec<CaughtEntry>,
    pub(crate) old_chain: crate::store::SwapChain,
    /// The old chain's link at the last covered record (`link_{covered−1}`):
    /// stepped once at the verify, then carried forward one HMAC per catch-up record and
    /// kept only when a round succeeds (a refused or cancelled round leaves it).
    pub(crate) old_link: crate::store::CarriedLink,
    /// Set by a stage that succeeded.
    pub(crate) spent: bool,
    /// The live state a stage replaced, for the host to drop off the edit path.
    pub(crate) retired: Option<Box<crate::engine::Retained>>,
    /// The store index a stage replaced (the old generation's), dropped with the build.
    pub(crate) retired_index: Option<crate::store::RetiredIndex>,
    /// Multi-writer compaction: each replayed delta change's keyed content digest, computed from
    /// its decoded body in the replay; the graph keeps those changes `ContentDigest::Owed`, as a
    /// full load leaves a change above S, and only a replayed S record that compacts settles the
    /// changes moving into S from here (no record read). Dropped with the build.
    pub(crate) replayed_digests: ReplayedDigests,
}

impl BuiltCut {
    /// The old generation's records the build covers (records `0..` this): the next catch-up
    /// reads from here.
    pub fn covered_old_records(&self) -> u64 {
        self.covered
    }

    /// The position the loaded document stands at: the cut's, then each catch-up's.
    pub fn applied_through(&self) -> ApplyPos {
        use crate::api::ReadText;
        self.doc
            .as_ref()
            .map_or(self.cut.at, |d| d.applied_through())
    }

    /// The new generation's next record index: one past the base records and every catch-up
    /// record.
    pub fn next_record_index(&self) -> RecordIndex {
        RecordIndex((self.cut.kept.len() + self.resealed.len()) as u64)
    }

    /// The catch-up rounds run.
    pub fn catch_up_rounds(&self) -> u32 {
        self.rounds
    }

    /// One catch-up round, off the edit path with no lock held: reads
    /// the old generation's records from [`BuiltCut::covered_old_records`] on (`old_generation`,
    /// the host's store as it stands), verifies each one's MAC under the old chain, re-seals it
    /// for the new generation, records its checksum and kind for the stage's check, and replays
    /// the records onto the loaded document. Refuses `MPCE-E568` on a record that is no change or
    /// S record (a purge since the build), `MPCE-E575`/`MPCE-E561` on a record that fails its
    /// checks, and `MPCE-E1082` (cancelled); a refused round changes nothing.
    pub fn catch_up<R: RecordSource>(
        &mut self,
        old_generation: R,
        cancel: &CutCancel,
    ) -> Result<CutDeltaBatch, crate::refusal::Refusal> {
        crate::engine::Doc::swap_catch_up(self, &old_generation, cancel)
    }
}

// no document content
impl std::fmt::Debug for BuiltCut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BuiltCut")
            .field("at", &self.cut.at)
            .field("covered", &self.covered)
            .field("rounds", &self.rounds)
            .field("resealed", &self.resealed.len())
            .field("spent", &self.spent)
            .field("retired", &self.retired.is_some())
            .finish_non_exhaustive()
    }
}

/// Stage C's answer ([`crate::api::Engine::stage_cut`], the shape of [`CutAdopted`]): the
/// catch-up records the stage re-sealed under the lock, to write at `gen + 1` from
/// [`CutStaged::delta_start_index`] in the switch's transaction, and the switch window.
#[non_exhaustive]
#[must_use = "write delta_records at gen + 1, atomically switch generations, then call generation_switched(switch)"]
#[derive(PartialEq, Eq)]
pub struct CutStaged {
    /// The new generation's index of the first delta record.
    pub delta_start_index: RecordIndex,
    /// The records typed since the last catch-up, re-sealed (at most
    /// [`SMALL_DELTA_THRESHOLD`]).
    pub delta_records: Vec<crate::Canonical>,
    /// The old generation's records the cut replaces.
    pub dropped_records: u64,
    /// The old generation's records kept past the cut (catch-up and delta records).
    pub kept_records: u64,
    /// The new generation's window: open until the host switches.
    pub switch: crate::erase::SwitchPending,
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for CutStaged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CutStaged")
            .field("delta_start_index", &self.delta_start_index)
            .field("delta_records", &self.delta_records.len())
            .field("dropped_records", &self.dropped_records)
            .field("kept_records", &self.kept_records)
            .field("switch", &self.switch)
            .finish()
    }
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for EncodedCut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodedCut")
            .field("at", &self.cut.at)
            .field("base_records", &self.cut.records.len())
            .field("records", &self.records)
            .finish_non_exhaustive()
    }
}

/// One past change as recorded: enough for the host to revert it, report it
/// (`events_since`) or rebuild its subscribers' events.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangeShape {
    /// Its identities (one per author's change in a merged update; an edit that inserted more than
    /// 65,536 characters at one place has several, as `Change::ids` says).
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
