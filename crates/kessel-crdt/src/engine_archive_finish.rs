//! Steps (b) and (c) of an archiving purge, the live half (feature
//! `unstable-history-archive`). Step (b), off the edit path: the live store's records are written
//! again as a new generation without the purged content ([`EncodedArchivePurge`]), read back from
//! the host's staged bytes and checked ([`BuiltArchivePurge`]), and brought up to the records typed
//! meanwhile. Step (c), under the document's lock: [`HistoryArchive::stage_purge`] installs it and
//! returns what the host writes in its one switch transaction, the archive's part included.
//!
//! It is the Swap's path (`CutJob`, `EncodedCut`, `BuiltCut`, `Engine::stage_cut`) with two
//! differences: the new generation keeps every change record (a purge drops no history), and the
//! catch-up takes purges, a later purge started meanwhile being carried whole into it.

use super::{
    bug, Doc, LoadFailure, ReplayFrame, Retained, SwapResealedRun, SwapScratch, R,
    SWAP_POLL_RECORDS,
};
use crate::api::ReadText;
use crate::archive::purge_seam::ScannedArchive;
use crate::archive::{ArchiveError, ArchiveRefusal, HistoryArchive, PendingPurge};
use crate::codec::format::RecordIndex;
use crate::codec::{AnchorExt, RecordBody};
use crate::codec::{Codec, Door};
use crate::erase::SwitchPending;
use crate::graph::{RawId, SettledDigests};
use crate::history::{
    CaughtEntry, CutCancel, RecordSource, ReplayedDigests, SMALL_DELTA_THRESHOLD,
    SWAP_STAGE_C_MAX_ABOVE_S,
};
use crate::refusal::{CutReadbackReason, Refusal};
use crate::store::archive_finish::PurgeParts;
use crate::store::purge::{erase_record, targets_of_spans, Targets};
use crate::store::{index_commit_step, CarriedLink, ForkProof, MemSource, RetiredIndex, SwapChain};
use crate::{ApplyPos, Canonical, Config, Untrusted, Version};

/// A refusal of the engine's as the archive entries return it.
fn refused(r: Refusal) -> ArchiveError {
    ArchiveError::Refused(ArchiveRefusal::Read(r))
}

/// Step (b)'s output: the purged generation's records, sealed, and the purged archive's seal and
/// anchor. The host pre-writes [`EncodedArchivePurge::base_records`] at `gen + 1` and hands the
/// staged bytes back to [`EncodedArchivePurge::verify_staged`]. Its `Debug` prints counts and
/// epochs only.
#[non_exhaustive]
#[must_use = "pre-write base_records() to gen + 1, then call verify_staged() on the staged bytes"]
pub struct EncodedArchivePurge {
    base_records: Vec<Canonical>,
    carried: Carried,
    pre_purge_digest: [u8; 32],
    /// The purge's targets, which no staged record may still hold.
    targets: Targets,
    /// S at the snapshot, which is what the purged generation names: rewriting its records moves no
    /// change into or out of S.
    pre_stable: Vec<RawId>,
    pre_version: Version,
    pre_applied: ApplyPos,
    /// The purges still in progress in the purged generation: the document's, less this one.
    pre_pending: Vec<PendingPurge>,
    schema: crate::schema::Schema,
    config: Config,
}

/// What a build keeps from its encoding to its install.
struct Carried {
    target_purge_epoch: u64,
    purge_seal: Canonical,
    new_anchor: AnchorExt,
    /// The archived records the purge rewrote.
    rewritten: u64,
    /// The old generation's records the build stood on: records `0..` this.
    snapshot_records: u64,
    /// The purged generation's records before any catch-up.
    base_len: u64,
    /// The old generation's latest S record in the snapshot (0: none), and its index in the
    /// purged one: what a later change record names.
    s_from: u64,
    s_record: u64,
    /// The document the build is of.
    proof: ForkProof,
    /// The old generation's index commit over the records covered, stepped by each round.
    commit: [u8; 32],
    old_chain: SwapChain,
}

impl std::fmt::Debug for EncodedArchivePurge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodedArchivePurge")
            .field("target_purge_epoch", &self.carried.target_purge_epoch)
            .field("base_records", &self.base_records.len())
            .field("snapshot_records", &self.carried.snapshot_records)
            .field("pending_after", &self.pre_pending.len())
            .finish_non_exhaustive()
    }
}

impl EncodedArchivePurge {
    /// The purged generation built from `twin`, the document's copy as Step (b)'s job took it with
    /// `snapshot_records` records in its store, and `old_generation`, those records as the host
    /// holds them (read as stored, and dropped as soon as they are read): a fresh record 0 naming
    /// `scanned`'s anchor, then every record without the purge's content, the purge's own `0x09`
    /// parts and the compaction markers left out, a later purge's `0x09` parts kept. The digest, S,
    /// version, position and purges in progress [`EncodedArchivePurge::verify_staged`] checks are
    /// the twin's once this purge is taken off it; the twin is dropped before it returns.
    /// `MPCE-E1082` once `cancel` is set, nothing kept.
    pub(crate) fn build<R: RecordSource>(
        twin: Doc,
        target_purge_epoch: u64,
        snapshot_records: u64,
        scanned: ScannedArchive,
        old_generation: R,
        cancel: &CutCancel,
    ) -> Result<EncodedArchivePurge, ArchiveError> {
        Doc::purge_build(
            twin,
            (target_purge_epoch, snapshot_records),
            scanned,
            old_generation,
            cancel,
        )
        .map_err(refused)
    }

    /// The purge it finishes: one more than the archive anchor's `purge_epoch` before it.
    pub fn target_purge_epoch(&self) -> u64 {
        self.carried.target_purge_epoch
    }

    /// The purged generation's first records, in order, for the host to pre-write at `gen + 1`.
    pub fn base_records(&self) -> &[Canonical] {
        &self.base_records
    }

    /// The archive's purge seal (`0x05`): appended after the rewritten archive records in the
    /// switch's transaction ([`ArchivePurgeStaged::purge_seal`]), never before.
    pub fn purge_seal(&self) -> &Canonical {
        &self.carried.purge_seal
    }

    /// The archive anchor the purged generation's record 0 names.
    pub fn new_anchor(&self) -> AnchorExt {
        self.carried.new_anchor
    }

    /// The archived records the purge rewrote.
    pub fn rewritten_archive_records(&self) -> u64 {
        self.carried.rewritten
    }

    /// The purged generation's next record index: one past [`EncodedArchivePurge::base_records`].
    pub fn next_record_index(&self) -> RecordIndex {
        RecordIndex(self.carried.base_len)
    }

    /// The cut-state digest, in normal form, of the document with this purge finished: what the
    /// staged generation's load must give, brought to the same form. In-process and same-binary
    /// only, as `EncodedCut::pre_cut_digest`: never stored, never sent.
    pub fn pre_purge_digest(&self) -> [u8; 32] {
        self.pre_purge_digest
    }

    /// The staged read-back, off the edit path with no lock held. First, no record the host staged
    /// at `gen + 1` (`staged_records`, as its store gives them back, never memory) may still hold
    /// content this purge erases, or a digest over it. Then it loads the purged generation from
    /// those bytes and checks that the loaded document's S, version, applied position and purges
    /// in progress are the ones the build took, and then its cut-state digest. The digest is taken
    /// of a copy of each side in normal form (compacted to S and tiered, as a cut writes it): how
    /// far a document is compacted differs between a live one and its load, and is no part of what
    /// is checked. The copy is dropped; the document kept is the loaded one, as it loaded. The
    /// base records and the staged source are dropped before the digest is taken.
    ///
    /// Refuses `MPCE-E1084` (`Refusal::CutReadbackFailed`) and `MPCE-E1082` (cancelled). Either
    /// way nothing is switched: the host discards the staged generation and keeps the old one.
    ///
    /// **A store read that fails.** A host whose store read can fail (its `staged_records` give
    /// `None` for a record they hold) sees `MPCE-E1084` here, with the reason
    /// `CutReadbackReason::Load`: the staged records did not load. It checks its own store first.
    /// The purge stays hidden, is never erased, and finishes when it is resumed after the read
    /// works again.
    /// With the store sound, `MPCE-E1084` is a fault to report, never retried in a loop.
    pub fn verify_staged<R: RecordSource>(
        self,
        staged_records: R,
        cancel: &CutCancel,
    ) -> Result<BuiltArchivePurge, Refusal> {
        Doc::purge_verify(self, staged_records, cancel)
    }
}

/// A purged generation read back and checked, made only by
/// [`EncodedArchivePurge::verify_staged`]: catch-up rounds bring it to the old generation's latest
/// records, and [`HistoryArchive::stage_purge`] installs it. A refused stage takes nothing from it.
/// A stage that succeeds moves the replaced live state into it, for the host to drop off the edit
/// path, and it is spent then (`MPCE-E188` on reuse). Its `Debug` prints counts and epochs only.
#[non_exhaustive]
#[must_use = "catch up remaining deltas (> 16), install with HistoryArchive::stage_purge, then drop off the edit path"]
pub struct BuiltArchivePurge {
    carried: Carried,
    /// The position the loaded document stood at when it was read back, then each round's.
    applied: ApplyPos,
    /// The loaded document (taken by a stage that installs it with no delta).
    doc: Option<Box<Doc>>,
    /// Its replay frame: S's marks, and the S record they stand at (`BuiltCut`'s).
    frame: Vec<(u64, u64)>,
    frame_at: u64,
    /// The old generation's records covered.
    covered: u64,
    rounds: u32,
    /// Each catch-up record's old index, checksum and kind: read only to name one that differs.
    caught: Vec<CaughtEntry>,
    /// The old chain's link at the last covered record.
    old_link: CarriedLink,
    /// The replayed changes' content digests, for an S step that compacts (`BuiltCut`'s).
    replayed_digests: ReplayedDigests,
    spent: bool,
    /// The live state and index a stage replaced.
    retired: Option<Box<Retained>>,
    retired_index: Option<RetiredIndex>,
}

impl std::fmt::Debug for BuiltArchivePurge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BuiltArchivePurge")
            .field("target_purge_epoch", &self.carried.target_purge_epoch)
            .field("covered", &self.covered)
            .field("rounds", &self.rounds)
            .field("caught", &self.caught.len())
            .field("spent", &self.spent)
            .field(
                "retired",
                &(self.retired.is_some() || self.retired_index.is_some()),
            )
            .finish_non_exhaustive()
    }
}

impl BuiltArchivePurge {
    /// The purge it finishes ([`EncodedArchivePurge::target_purge_epoch`]).
    pub fn target_purge_epoch(&self) -> u64 {
        self.carried.target_purge_epoch
    }

    /// The old generation's records it covers (records `0..` this): the next catch-up reads from
    /// here.
    pub fn covered_old_records(&self) -> u64 {
        self.covered
    }

    /// The position the loaded document stands at: the read-back's, then each catch-up's.
    pub fn applied_through(&self) -> ApplyPos {
        self.applied
    }

    /// The purged generation's next record index: one past the base records and every catch-up
    /// record.
    pub fn next_record_index(&self) -> RecordIndex {
        RecordIndex(
            self.carried
                .base_len
                .saturating_add(self.caught.len() as u64),
        )
    }

    /// The catch-up rounds run.
    pub fn catch_up_rounds(&self) -> u32 {
        self.rounds
    }

    /// One catch-up round, off the edit path with no lock held: the old generation's records from
    /// [`BuiltArchivePurge::covered_old_records`] on, each one's MAC verified under the old chain,
    /// sealed again for the purged generation and replayed onto a copy of the loaded document. A
    /// later purge started meanwhile is carried whole: its change records, and its `0x09` parts as
    /// they were, still in progress in the purged generation. Refuses `MPCE-E568` on a record no
    /// purge in progress leaves (a compaction marker), `MPCE-E575`/`MPCE-E561` on one that fails
    /// its checks, and `MPCE-E1082` (cancelled); a refused round changes nothing.
    ///
    /// A host whose store read can fail (its `old_generation` gives `None` for a record it holds)
    /// sees `MPCE-E561` here. It checks its own store first. The purge stays hidden, is never
    /// erased, and finishes when it is resumed after the read works again.
    pub fn catch_up<R: RecordSource>(
        &mut self,
        old_generation: R,
        cancel: &CutCancel,
    ) -> Result<PurgeDeltaBatch, Refusal> {
        Doc::purge_catch_up(self, &old_generation, cancel)
    }
}

/// One catch-up round's records ([`BuiltArchivePurge::catch_up`]): the host pre-writes them at
/// `gen + 1` from [`PurgeDeltaBatch::start_index`] on, before the next round or the stage.
#[non_exhaustive]
#[must_use = "pre-write records at gen + 1 starting at start_index before the next round or stage_purge"]
#[derive(PartialEq, Eq)]
pub struct PurgeDeltaBatch {
    /// The purged generation's index of the first record.
    pub start_index: RecordIndex,
    /// The re-sealed records, in order.
    pub records: Vec<Canonical>,
    /// The old generation's records the build covers after this round (records `0..` this).
    pub covered_old_records: u64,
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for PurgeDeltaBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PurgeDeltaBatch")
            .field("start_index", &self.start_index)
            .field("records", &self.records.len())
            .field("covered_old_records", &self.covered_old_records)
            .finish()
    }
}

/// Step (c)'s output ([`HistoryArchive::stage_purge`]): what the host commits in one transaction
/// with the generation switch. Its `Debug` prints counts and epochs only.
#[non_exhaustive]
#[must_use = "commit delta_records at gen + 1, apply staged archive replacements + purge_seal, atomically switch generations, delete staging, then call Engine::generation_switched(switch), delete the old generation, and ensure the deleted bytes are gone from your storage before reporting erased"]
#[derive(PartialEq, Eq)]
pub struct ArchivePurgeStaged {
    /// The purge this finishes.
    pub target_purge_epoch: u64,
    /// The purged generation's index of the first delta record.
    pub delta_start_index: RecordIndex,
    /// The records typed since the last catch-up, re-sealed (at most
    /// `crate::history::SMALL_DELTA_THRESHOLD`).
    pub delta_records: Vec<Canonical>,
    /// The archive's purge seal, appended after its rewritten records.
    pub purge_seal: Canonical,
    /// The new generation's window: open until the host switches.
    pub switch: SwitchPending,
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for ArchivePurgeStaged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArchivePurgeStaged")
            .field("target_purge_epoch", &self.target_purge_epoch)
            .field("delta_start_index", &self.delta_start_index)
            .field("delta_records", &self.delta_records.len())
            .field("switch", &self.switch)
            .finish_non_exhaustive()
    }
}

impl Doc {
    /// [`EncodedArchivePurge::build`]; `(epoch, records)` its purge and its snapshot's records.
    fn purge_build<S: RecordSource>(
        mut twin: Doc,
        (epoch, records): (u64, u64),
        scanned: ScannedArchive,
        old: S,
        cancel: &CutCancel,
    ) -> R<EncodedArchivePurge> {
        cancel.poll()?;
        let head = twin
            .pending_purges()
            .first()
            .filter(|p| p.target_purge_epoch == epoch)
            .ok_or(bug("a purge's build is of the first purge in progress"))?;
        let targets = targets_of_spans(&head.spans);
        let purged = twin.store.purged_generation(
            &old,
            &scanned.anchor,
            (epoch, &targets),
            records,
            cancel,
        )?;
        // what the copy owes, read while this purge is still in progress on it: a purged change
        // settles as erased, as a load of the purged generation has it
        let (owed, _) = twin.store.all_owed_polled(&old, false, Some(cancel))?;
        // the old generation goes as soon as it is read: a host read snapshot closes here
        drop(old);
        cancel.poll()?;
        let proof = twin
            .store
            .fork_proof()
            .ok_or(bug("a purge's build works on a copy of the document"))?;
        // this purge finished on the copy: what a load of the purged generation gives
        twin.store.end_head_purge(epoch)?;
        let pre_purge_digest = twin.purge_normal_digest(&owed, cancel)?;
        drop(owed);
        let encoded = EncodedArchivePurge {
            carried: Carried {
                target_purge_epoch: epoch,
                purge_seal: scanned.seal,
                new_anchor: scanned.anchor,
                rewritten: scanned.rewritten,
                snapshot_records: records,
                base_len: purged.records.len() as u64,
                s_from: purged.s_from,
                s_record: purged.s_record,
                proof,
                commit: twin.store.index_commit(),
                old_chain: twin.store.swap_chain(),
            },
            base_records: purged.records,
            pre_purge_digest,
            targets,
            pre_stable: twin.store.graph.stable_frontier(),
            pre_version: twin.version(),
            pre_applied: twin.applied_through(),
            pre_pending: twin.pending_purges().to_vec(),
            schema: twin.schema.clone(),
            config: twin.config.clone(),
        };
        drop(twin);
        cancel.poll()?;
        Ok(encoded)
    }

    /// The cut-state digest of this document in normal form: a copy (copy on write, dropped before
    /// it returns) with every digest of `owed` settled, every change in S compacted and its agents
    /// tiered as a cut of it writes them, by the Swap's own pre-encode copy
    /// (`Doc::swap_pre_encode`, `Doc::swap_pre_encode_mw`). So it says what the state is, not how
    /// far this document happens to be compacted or settled. `owed` is every digest it owes
    /// (`Store::all_owed_polled`): no record is read here. In single-replica mode with every change
    /// compacted there is no copy to make: the document is in that form. This document is
    /// unchanged. `cancel` is polled as in the Swap's build (`MPCE-E1082`).
    fn purge_normal_digest(&self, owed: &SettledDigests, cancel: &CutCancel) -> R<[u8; 32]> {
        cancel.poll()?;
        let scratch = if self.config.single_replica {
            self.swap_pre_encode(&MemSource(Vec::new()), owed, Some(cancel))?
        } else {
            Some(self.swap_pre_encode_mw(owed, Some(cancel))?)
        };
        cancel.poll()?;
        scratch
            .as_ref()
            .map_or(self, |(copy, _)| copy)
            .cut_state_digest_cancellable(cancel)
    }

    /// The staged generation holds nothing of the finished purge: no record of `staged` in which
    /// the rewrite would still erase something (`purge::erase_record`: a target's content, or the
    /// content digest of a change that held one). Read from the staged bytes before anything is
    /// loaded or brought to normal form, since that form keeps no digest per change below S, and a
    /// load hides what a later purge in progress names. A hit is `MPCE-E1084`, naming the record
    /// (`MPCE-E563`). A record that doesn't decode is left for the load to refuse. `cancel` is
    /// polled every [`SWAP_POLL_RECORDS`] records.
    fn purge_staged_erased(
        e: &EncodedArchivePurge,
        staged: &dyn RecordSource,
        cancel: &CutCancel,
    ) -> R<()> {
        for j in 0..staged.len() {
            if j.is_multiple_of(SWAP_POLL_RECORDS) {
                cancel.poll()?;
            }
            let record = RecordIndex(j);
            let decoded = staged
                .read_cow(record)
                .and_then(|b| Codec::decode_records(Untrusted(&b), &e.config.limits).ok());
            let Some(records) = decoded else {
                continue;
            };
            for mut rec in records.into_vec() {
                if !erase_record(&mut rec, &e.targets).is_empty() {
                    return Err(Refusal::CutReadbackFailed {
                        reason: CutReadbackReason::Load(Box::new(LoadFailure {
                            refusal: Refusal::LoadCheck { record },
                            record: Some(record),
                            valid_prefix: j,
                        })),
                    });
                }
            }
        }
        cancel.poll()
    }

    /// [`EncodedArchivePurge::verify_staged`]: the staged records hold nothing of the purge
    /// ([`Doc::purge_staged_erased`]), then they load to the state the build took
    /// ([`Doc::purge_read_back`]).
    fn purge_verify<S: RecordSource>(
        e: EncodedArchivePurge,
        staged: S,
        cancel: &CutCancel,
    ) -> R<BuiltArchivePurge> {
        cancel.poll()?;
        Doc::purge_staged_erased(&e, &staged, cancel)?;
        Doc::purge_read_back(e, staged, cancel)
    }

    /// The staged generation loaded and compared, as `Doc::swap_verify`. The purged one holds
    /// change records after its checkpoint, so a load of it may compact and owe digests as the
    /// live document doesn't: S, the version, the applied position and the purges in progress are
    /// compared on the document as it loaded, then the state digests in normal form
    /// ([`Doc::purge_normal_digest`]). The document kept is the loaded one, as it loaded.
    fn purge_read_back<S: RecordSource>(
        e: EncodedArchivePurge,
        staged: S,
        cancel: &CutCancel,
    ) -> R<BuiltArchivePurge> {
        cancel.poll()?;
        let EncodedArchivePurge {
            base_records,
            carried,
            pre_purge_digest,
            targets: _,
            pre_stable,
            pre_version,
            pre_applied,
            pre_pending,
            schema,
            config,
        } = e;
        // nothing reads the base records again: what goes on is what the host staged
        drop(base_records);
        let failed = |reason: CutReadbackReason| Refusal::CutReadbackFailed { reason };
        // a cancel seen inside a walk is the cancel, not a read-back fault
        let fault = |f: LoadFailure| {
            if f.refusal == Refusal::CutCancelled {
                Refusal::CutCancelled
            } else {
                failed(CutReadbackReason::Load(Box::new(f)))
            }
        };
        let after_load = |refusal: Refusal| {
            fault(LoadFailure {
                refusal,
                record: None,
                valid_prefix: 0,
            })
        };
        let (doc, report) =
            Doc::load_keeping_kids_s(schema, config, &staged, Some(cancel)).map_err(fault)?;
        if report.stable_record.is_some() {
            return Err(failed(CutReadbackReason::StableBehindHead));
        }
        cancel.poll()?;
        // on the document as it loaded: single-replica mode's normal form moves its copy's S to
        // the head, so an S that differs shows only here
        if doc.store.graph.stable_frontier() != pre_stable
            || doc.version() != pre_version
            || doc.applied_through() != pre_applied
            || doc.pending_purges() != pre_pending.as_slice()
            || doc.store.record_count() != carried.base_len
        {
            return Err(failed(CutReadbackReason::StateMismatch));
        }
        // what the loaded document owes, read from the staged bytes, which go then
        let (owed, _) = doc
            .store
            .all_owed_polled(&staged, false, Some(cancel))
            .map_err(after_load)?;
        drop(staged);
        cancel.poll()?;
        let digest = doc.purge_normal_digest(&owed, cancel).map_err(after_load)?;
        if digest != pre_purge_digest {
            return Err(failed(CutReadbackReason::StateMismatch));
        }
        cancel.poll()?;
        let covered = carried.snapshot_records;
        Ok(BuiltArchivePurge {
            applied: doc.applied_through(),
            frame: doc.store.graph.stable_marks(),
            frame_at: doc.store.s_record(),
            old_link: doc.store.swap_old_link(&carried.old_chain, covered),
            doc: Some(Box::new(doc)),
            carried,
            covered,
            rounds: 0,
            caught: Vec::new(),
            replayed_digests: ReplayedDigests::new(),
            spent: false,
            retired: None,
            retired_index: None,
        })
    }

    /// [`BuiltArchivePurge::catch_up`], as `Doc::swap_catch_up`: whole or nothing.
    fn purge_catch_up(
        built: &mut BuiltArchivePurge,
        old: &dyn RecordSource,
        cancel: &CutCancel,
    ) -> R<PurgeDeltaBatch> {
        cancel.poll()?;
        if built.spent {
            return Err(Refusal::WrongReplica);
        }
        let len = old.len();
        let (start_index, records, caught, old_link, commit) =
            Doc::purge_reseal_from(built, old, len, Some(cancel))?;
        cancel.poll()?;
        if !records.is_empty() {
            let (d, frame, frame_at, stash) =
                Doc::purge_replay_scratch(built, start_index.0, &records, Some(cancel))?;
            built.applied = d.applied_through();
            built.doc = Some(d);
            built.frame = frame;
            built.frame_at = frame_at;
            built.replayed_digests = stash;
            built.old_link = old_link;
            built.caught.extend(caught);
            built.carried.commit = commit;
            built.covered = len;
        }
        built.rounds += 1;
        Ok(PurgeDeltaBatch {
            start_index,
            records,
            covered_old_records: built.covered,
        })
    }

    /// The old generation's records from the build's covered count to `len`, verified under the
    /// old chain and sealed for the purged generation on the loaded document's chain, as
    /// `Doc::swap_reseal_from`. Takes nothing.
    fn purge_reseal_from(
        built: &BuiltArchivePurge,
        old: &dyn RecordSource,
        len: u64,
        cancel: Option<&CutCancel>,
    ) -> R<SwapResealedRun> {
        let doc = built
            .doc
            .as_deref()
            .ok_or(bug("an archive purge's build without its loaded document"))?;
        let c = &built.carried;
        let (n, base) = (c.snapshot_records, c.base_len);
        // the purged generation's index of the S record a later change record names: every record
        // after the snapshot is kept, and before it only the snapshot's latest is named
        let s_map = |s: u64| -> Option<u64> {
            if s >= n {
                Some(s - n + base)
            } else {
                (s == c.s_from).then_some(c.s_record)
            }
        };
        let from = built.covered;
        let start = base
            .checked_add(from.checked_sub(n).ok_or(bug(
                "an archive purge's build covers fewer records than its snapshot",
            ))?)
            .ok_or(bug("a record index past u64"))?;
        let mut links = doc.store.swap_links();
        let mut old_link = built.old_link.clone();
        let mut commit = c.commit;
        let mut records = Vec::new();
        let mut caught = Vec::new();
        for (k, j) in (from..len).enumerate() {
            let k = k as u64;
            if let Some(x) = cancel.filter(|_| k.is_multiple_of(SWAP_POLL_RECORDS)) {
                x.poll()?;
            }
            let (r, crc, kind) = doc.store.purge_reseal(
                old,
                (&c.old_chain, &mut old_link),
                j,
                links.as_mut(),
                start.saturating_add(k),
                &s_map,
            )?;
            records.push(r);
            commit = index_commit_step(&commit, j, crc, kind);
            caught.push((j, crc, kind));
        }
        Ok((RecordIndex(start), records, caught, old_link, commit))
    }

    /// `records` (the purged generation's from `start` on) replayed onto a copy of the build's
    /// document and frame, as `Doc::swap_replay_scratch` does: whole or nothing, the build as it
    /// was. A purge in progress whose last part isn't here is a fault: Step (a) is one transaction.
    fn purge_replay_scratch(
        built: &BuiltArchivePurge,
        start: u64,
        records: &[Canonical],
        cancel: Option<&CutCancel>,
    ) -> R<SwapScratch> {
        let mut d = Box::new(
            built
                .doc
                .as_deref()
                .ok_or(bug("an archive purge's build without its loaded document"))?
                .clone_same_identity(),
        );
        let (mut frame, mut frame_at) = (built.frame.clone(), built.frame_at);
        let mut stash = built.replayed_digests.clone();
        let mut rf = ReplayFrame {
            frame: &mut frame,
            frame_at: &mut frame_at,
            stash: &mut stash,
        };
        match d.replay_purge_records(start, records, &mut rf, cancel) {
            Ok(()) => Ok((d, frame, frame_at, stash)),
            Err(Refusal::CutCancelled) => Err(Refusal::CutCancelled),
            Err(refusal) => Err(Refusal::CutReadbackFailed {
                reason: CutReadbackReason::Load(Box::new(LoadFailure {
                    refusal,
                    record: None,
                    valid_prefix: 0,
                })),
            }),
        }
    }

    /// `records`, from index `start` on, taken and applied one by one as this document's load
    /// would have (`Doc::replay_one_record`), a purge's records included. No record is read back:
    /// an S step that compacts settles from the stash.
    fn replay_purge_records(
        &mut self,
        start: u64,
        records: &[Canonical],
        rf: &mut ReplayFrame<'_>,
        cancel: Option<&CutCancel>,
    ) -> R<()> {
        let src = MemSource(Vec::new());
        let mut parts = PurgeParts::default();
        let mut at = start;
        for r in records {
            if let Some(c) = cancel {
                c.poll()?;
            }
            // the graph's compaction off while the store takes the record, as
            // `Doc::replay_one_record`
            let on = std::mem::replace(&mut self.store.graph.compaction, false);
            let taken = self.store.purge_swap_take(at, r, &mut parts, &src);
            self.store.graph.compaction = on;
            let rec = taken?;
            // a purge in progress is the store's alone: its change record hid the text
            if !matches!(rec.body, RecordBody::PurgePending(_)) {
                self.replay_taken_record(at, rec, &src, rf)?;
            }
            at = at.saturating_add(1);
        }
        if parts.unfinished() {
            return Err(Refusal::LoadCheck {
                record: RecordIndex(at),
            });
        }
        Ok(())
    }

    /// [`HistoryArchive::stage_purge`] on this document, as a [`Refusal`].
    fn stage_archive_purge(
        &mut self,
        built: &mut BuiltArchivePurge,
        old: &dyn RecordSource,
    ) -> R<ArchivePurgeStaged> {
        // `Engine::stage_cut`'s order, nothing taken from `built` on any refusal
        self.alive()?;
        self.sr_s_at_head()?;
        self.store.s_record_held(old)?;
        self.store.head_held(old)?;
        self.sr_store_current(old)?;
        if built.spent {
            return Err(Refusal::WrongReplica);
        }
        // E188: another document's build, or one of a generation since replaced; this purge the
        // first in progress
        let c = &built.carried;
        self.store
            .purge_check_proof(&c.proof, c.target_purge_epoch)?;
        self.switch_held()?;
        self.holders_released()?;
        // E568: a relayed purge applied and not yet named by its own purge in progress
        self.store.purges_named()?;
        let len = self.store.record_count();
        if old.len() != len {
            return Err(Refusal::LoadCheck {
                record: RecordIndex(old.len().min(len)),
            });
        }
        let remaining = len.saturating_sub(built.covered);
        self.store.swap_caught_held(
            &c.commit,
            built.covered,
            &built.caught,
            remaining <= SMALL_DELTA_THRESHOLD,
        )?;
        if remaining > SMALL_DELTA_THRESHOLD {
            return Err(Refusal::CutDeltaTooLarge {
                remaining,
                limit: SMALL_DELTA_THRESHOLD,
            });
        }
        let above = self.swap_above_s();
        if remaining > 0 && above > SWAP_STAGE_C_MAX_ABOVE_S {
            self.store.graph.swap_deferrals.add(1);
            return Err(Refusal::CutSwapDeferred {
                changes_above_s: above,
                limit: SWAP_STAGE_C_MAX_ABOVE_S,
            });
        }
        // the delta, re-sealed and replayed onto a scratch copy before anything is taken
        let (delta_start, delta_records, delta_caught, _, _) =
            Doc::purge_reseal_from(built, old, len, None)?;
        self.store.swap_batch_held(&delta_caught)?;
        let scratch = if delta_records.is_empty() {
            None
        } else {
            Some(Doc::purge_replay_scratch(
                built,
                delta_start.0,
                &delta_records,
                None,
            )?)
        };
        self.purge_stage_fits(
            match &scratch {
                Some((d, ..)) => d,
                None => built
                    .doc
                    .as_deref()
                    .ok_or(bug("an archive purge's build without its loaded document"))?,
            },
            delta_start.0.saturating_add(delta_records.len() as u64),
        )?;
        let doc = match scratch {
            Some((d, ..)) => d,
            None => built
                .doc
                .take()
                .ok_or(bug("an archive purge's build without its loaded document"))?,
        };
        // nothing refuses from here on. As after a load: the history is the host's store's
        self.evict_history();
        let doc = *doc;
        let (graph, index) = self.store.purge_install(doc.store);
        let (texts, structs) = self.swap_install_roots(doc.texts, doc.structs);
        self.sr_drop_kids_s();
        self.sr_check_kids_at_rest("stage_purge");
        built.retired = Some(Box::new(Retained {
            graph,
            texts,
            structs: Some(structs),
        }));
        built.retired_index = Some(index);
        built.spent = true;
        Ok(ArchivePurgeStaged {
            target_purge_epoch: built.carried.target_purge_epoch,
            delta_start_index: delta_start,
            delta_records,
            purge_seal: built.carried.purge_seal.clone(),
            switch: self.open_switch(),
        })
    }

    /// Whether `d`, the document a stage is about to install, is this one with its first purge
    /// finished: at this head with S at its head, holding `records` records, and the later purges
    /// in progress the same ones. Anything else is a fault of the build's.
    fn purge_stage_fits(&self, d: &Doc, records: u64) -> R<()> {
        if d.swap_s_behind() {
            return Err(Refusal::CutReadbackFailed {
                reason: CutReadbackReason::StableBehindHead,
            });
        }
        let after = self.pending_purges().get(1..).unwrap_or_default();
        if d.applied_through() != self.store.graph.applied
            || d.store.record_count() != records
            || d.pending_purges() != after
        {
            return Err(bug(
                "an archive purge's caught-up document isn't at the live head",
            ));
        }
        Ok(())
    }
}

impl HistoryArchive {
    /// Step (c) of an archiving purge, under the host's lock: installs `built`, the purged
    /// generation read back and caught up, in place of the document's store and state, and returns
    /// what the host commits with the switch. `old_generation` is the host's live store as it
    /// stands: at most `crate::history::SMALL_DELTA_THRESHOLD` records are read from it.
    ///
    /// Checks, in order, nothing changed and nothing taken from `built` on a refusal: usable
    /// (`MPCE-E990`), S at the head (`MPCE-E1013`), the S record held (`MPCE-E580`), the host's
    /// store this document's (`MPCE-E1018`), `built` not spent, this document's and for its first
    /// purge in progress (`MPCE-E188`), no switch open (`MPCE-E584`), no live read snapshot or
    /// attached fork (`MPCE-E964`), every applied purge named by a purge in progress
    /// (`MPCE-E568`), the caught-up records the ones the host's store took (`MPCE-E563`), at most
    /// the threshold left to catch up (`MPCE-E1085`), and the changes above S within the stage's
    /// bound (`MPCE-E1086`).
    ///
    /// A relayed purge that arrives during the build does not cost the build. The stage is
    /// `MPCE-E568` only until `HistoryArchive::start_rewrite_after` has named it; its change
    /// record and its `0x09` parts are then records like any typed meanwhile, which
    /// [`BuiltArchivePurge::catch_up`] or the stage's own delta takes, and it is still in progress
    /// after this one's switch. So on `MPCE-E568` a host names the purge, appends its records and
    /// tries a catch-up and the stage again, before it thinks of building anew.
    ///
    /// After it the finished purge is no longer in progress (`Doc::has_pending_purge` is `false`
    /// unless a later one is queued) and a store switch is open: release it with
    /// `Engine::generation_switched` once the transaction is durable. Drop `built` off the edit
    /// path: it holds the replaced state.
    ///
    /// **When it fails.** Each refusal above is typed and leaves the purge in progress, hidden and
    /// not erased, and `built` as it was: the host does what the refusal names (closes a snapshot,
    /// releases the switch, catches up, moves S) and stages again, or drops `built` and builds
    /// anew from what it staged. It counts its own tries, tells its owner when the purge keeps
    /// failing, and never shows it as done before this transaction is durable and its own cleanup
    /// is finished ([`HistoryArchive::prepare_pending_purge`]). A host whose store read can fail
    /// (its `old_generation` gives `None` for a record it holds) sees `MPCE-E561` here: it checks
    /// its own store first, and the purge, hidden and never erased, finishes when it is resumed
    /// after the read works again.
    pub fn stage_purge(
        doc: &mut Doc,
        built: &mut BuiltArchivePurge,
        old_generation: &dyn RecordSource,
    ) -> Result<ArchivePurgeStaged, ArchiveError> {
        doc.stage_archive_purge(built, old_generation)
            .map_err(refused)
    }
}
