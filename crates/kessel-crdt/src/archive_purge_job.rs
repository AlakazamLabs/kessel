//! Step (b) of an archiving purge, the archive's half: [`ArchivePurgeJob`] scans the
//! archived records in order, off the document's lock, rewrites the ones that hold what the head
//! purge in progress erases, and seals the result. It reads one archived record at a time, writes
//! nothing itself, and goes on after a crash from what the host staged ([`ArchivePurgeStaging`]).

use super::purge::{Rewriter, Turned};
use super::purge_seam::ScannedArchive;
use super::sealed::{
    bytes_at, exactly_anchored, lineage_of, refused, seal_body, verified, NO_ANCHOR,
};
use super::{
    mac_key, same, ArchiveError, ArchiveIndex, ArchiveRefusal, ArchiveStore, ArchiveStoreError,
    EncodedArchivePurge, PendingPurge,
};
use crate::codec::{AnchorExt, ArchiveBody, PurgeSealBody};
use crate::engine::Doc;
use crate::graph::digest::archive_chain_next;
use crate::history::{CutCancel, RecordSource};
use crate::store::purge::targets_of_spans;
use crate::store::purge_room::{behind_length, ceiling_of, within, Needs};
use crate::{ApplyPos, Canonical, Limits};

/// What the host staged of a purge's archive scan ([`ArchivePurgeJob::step_archive_record`]'s
/// outcomes), for its `target_purge_epoch`: read back by
/// [`ArchivePurgeJob::verify_or_reset_staging`] when the scan goes on after a restart.
pub trait ArchivePurgeStaging {
    /// How many of the archive's records, from 0, were scanned and their outcomes persisted.
    fn scanned_through(&self) -> u64;

    /// The replacement of the archive's record `index`: `None` when it was
    /// [`ArchiveRecordOutcome::Clean`], else the bytes of [`ArchiveRecordOutcome::Rewritten`]'s
    /// record.
    fn read_staged(&self, index: ArchiveIndex) -> Result<Option<Vec<u8>>, ArchiveStoreError>;
}

/// What the scan made of one archived record. Its `Debug` prints the index.
#[non_exhaustive]
#[derive(PartialEq, Eq)]
pub enum ArchiveRecordOutcome {
    /// The record holds nothing the purge erases: it stays as it is, byte for byte.
    Clean {
        /// The record's index.
        index: ArchiveIndex,
    },
    /// The record was rewritten without what the purge erases, for its own place.
    Rewritten {
        /// The record's index.
        index: ArchiveIndex,
        /// What replaces it.
        record: Canonical,
    },
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for ArchiveRecordOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Clean { index } => f.debug_struct("Clean").field("index", index).finish(),
            Self::Rewritten { index, .. } => f
                .debug_struct("Rewritten")
                .field("index", index)
                .finish_non_exhaustive(),
        }
    }
}

/// Where the scan stands: what the records before its cursor came to.
struct Scan {
    /// The next record to scan.
    next: u64,
    /// The anchor chain over the scanned records' MACs as they are stored: over all of them, the
    /// live anchor's.
    stored_mac: [u8; 16],
    /// The same chain over the purged archive's records.
    anchor_mac: [u8; 16],
    /// The indexes of the records rewritten, ascending: what the purge seal names.
    dirty: Vec<u64>,
}

impl Scan {
    fn new() -> Scan {
        Scan {
            next: 0,
            stored_mac: NO_ANCHOR.anchor_mac,
            anchor_mac: NO_ANCHOR.anchor_mac,
            dirty: Vec::new(),
        }
    }
}

/// What purges can make of an archived segment of `len` bytes holding `records`: its longest
/// record's ceiling, and its own length with every record at its ceiling.
fn piece_needs(
    len: usize,
    records: &[Vec<u8>],
    limits: &Limits,
    cancel: &CutCancel,
) -> Result<Needs, ArchiveError> {
    let len = len as u64;
    let (mut longest, mut now, mut most) = (0, 0u64, 0u64);
    for r in records {
        cancel.poll().map_err(refused)?;
        let ceiling = ceiling_of(r, limits).map_err(refused)?;
        longest = ceiling.max(longest);
        now = now.saturating_add(behind_length(r.len() as u64));
        most = most.saturating_add(behind_length(ceiling));
    }
    // the segment's own body is behind a length too, which may take more bytes then
    let grown = len.saturating_sub(now).saturating_add(most);
    let lengths = length_of(grown).saturating_sub(length_of(len));
    Ok(Needs {
        record: longest,
        archive_record: grown.saturating_add(lengths).saturating_add(1),
    })
}

/// The bytes the length `n` takes.
fn length_of(n: u64) -> u64 {
    behind_length(n).saturating_sub(n)
}

/// At least the length of the purge seal after `records` archived records, all of them rewritten.
fn seal_at_most(records: u64) -> u64 {
    /// Everything but the indexes: the record's frame, the seal's fields, its MAC and checksum.
    const FIXED: u64 = 128;
    records
        .saturating_mul(length_of(records))
        .saturating_add(FIXED)
}

/// Step (b) of an archiving purge, off the document's lock: an owned, `Send` job for the first
/// purge in progress, made by `HistoryArchive::prepare_pending_purge`. The same job comes out
/// right after `HistoryArchive::start_purge` and after a crash and `Doc::load`.
///
/// 1. [`ArchivePurgeJob::verify_or_reset_staging`]: the archive is the one the live store names,
///    and the scan goes on from what the host staged (from 0 with nothing staged).
/// 2. [`ArchivePurgeJob::step_archive_record`] until [`ArchivePurgeJob::next_archive_index`] is
///    `None`, the host persisting each outcome with its new `scanned_through`.
/// 3. [`ArchivePurgeJob::finish_build`]: the purge seal, the purged archive's anchor and the purged
///    live generation.
///
/// Nothing the job makes counts before the live store switches: dropping it, at any point, leaves
/// the archive and the document as they were. Its `Debug` prints counts and the epoch.
///
/// Every failed call is a typed error, and the purge stays in progress, hidden and not erased: the
/// host counts its tries and never shows the purge as done
/// ([`HistoryArchive::prepare_pending_purge`](super::HistoryArchive::prepare_pending_purge) says
/// what it does then). A host whose store read can fail (its [`RecordSource`] gives `None` for a
/// record it holds) sees `MPCE-E561` from [`ArchivePurgeJob::finish_build`] and
/// `BuiltArchivePurge::catch_up`, and `MPCE-E1084` from `EncodedArchivePurge::verify_staged`: it
/// checks its own store first, and the purge, hidden and never erased, finishes when it is resumed
/// after the read works again.
#[non_exhaustive]
#[must_use = "scan archive records, call finish_build(), or drop off the edit path"]
pub struct ArchivePurgeJob {
    /// The copy-on-write twin of the document when the job was made.
    doc: Doc,
    /// The purge the job finishes: the first in progress.
    head: PendingPurge,
    /// The position of the last purge its `0x09` or a finished one names, for the seal and the
    /// anchor (`Store::head_purge_at`): never a later purge's.
    purge_at: ApplyPos,
    /// The live store's records when the job was made.
    snapshot_records: u64,
    /// The archive as the live store names it.
    anchor: AnchorExt,
    /// The longest record purges can make of the live store's (`Store::purge_needs`).
    live_needs: u64,
    /// Whether both stores' records were found within the limits ([`ArchivePurgeJob::judge`]).
    judged: bool,
    rewriter: Rewriter,
    scan: Scan,
}

// counts and the epoch: no targets, lineage, key or MAC
impl std::fmt::Debug for ArchivePurgeJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArchivePurgeJob")
            .field("target_purge_epoch", &self.head.target_purge_epoch)
            .field("archive_records", &self.anchor.records)
            .field("scanned", &self.scan.next)
            .field("rewritten", &self.scan.dirty.len())
            .field("snapshot_records", &self.snapshot_records)
            .finish_non_exhaustive()
    }
}

impl ArchivePurgeJob {
    /// The job for `head`, the first purge in progress of `doc` (the document's twin, its live
    /// store `snapshot_records` long and naming `anchor`).
    pub(crate) fn new(
        doc: Doc,
        head: PendingPurge,
        purge_at: ApplyPos,
        snapshot_records: u64,
        anchor: AnchorExt,
        live_needs: u64,
    ) -> Result<ArchivePurgeJob, ArchiveRefusal> {
        let (header, config) = doc.archive_place_parts();
        let key = mac_key(config)?;
        let targets = targets_of_spans(&head.spans);
        // as `within` takes them: `archive_record_bytes` at least what its field asks. A string in
        // an archived record may be longer than a limit lowered since: no purge makes one longer
        let l = &config.limits;
        let limits = l
            .with_record_bytes(l.record_bytes)
            .with_string_bytes_per_op(l.string_bytes_per_op.max(l.record_bytes));
        let rewriter = Rewriter::new(&key, &lineage_of(header), &limits, &targets);
        Ok(ArchivePurgeJob {
            doc,
            head,
            purge_at,
            snapshot_records,
            anchor,
            live_needs,
            judged: false,
            rewriter,
            scan: Scan::new(),
        })
    }

    /// The purge the job finishes ([`PendingPurge::target_purge_epoch`]).
    pub fn target_purge_epoch(&self) -> u64 {
        self.head.target_purge_epoch
    }

    /// How many records the archive holds: the scan's length.
    pub fn total_archive_records(&self) -> u64 {
        self.anchor.records
    }

    /// The record [`ArchivePurgeJob::step_archive_record`] scans next (`None`: all are scanned).
    pub fn next_archive_index(&self) -> Option<ArchiveIndex> {
        (self.scan.next < self.anchor.records).then_some(ArchiveIndex(self.scan.next))
    }

    /// The live store's records when the job was made (records `0..` this): the ones the build
    /// reads, and the ones a later catch-up starts after.
    pub fn snapshot_record_count(&self) -> u64 {
        self.snapshot_records
    }

    /// Before the scan, and again after a restart: the archive is exactly the one the live store
    /// names, and the scan goes on from the outcomes the host staged. The index it goes on from is
    /// returned, `0` when nothing usable is staged: the host clears its staged rows and scans from
    /// the first record.
    ///
    /// The archive's checks are the open's, in its order and with its codes (`MPCE-E1041` to
    /// `MPCE-E1046`, `MPCE-E1070`); anything past what the live store names, whole or torn, is
    /// `MPCE-E1045`: [`HistoryArchive::open_store`](super::HistoryArchive::open_store) takes an
    /// unfinished cut back.
    ///
    /// Then the limits: every record of the live store and of the archive, at the most bytes purges can
    /// make of it, is within the ones in force, or it is `MPCE-E1089` (`Refusal::PurgeNeedsLimit` with
    /// `started: true`). It names a `Limits::record_bytes` that is enough for the whole purge, so a
    /// host raises it once (`Limits::with_record_bytes`, which keeps `archive_record_bytes` above it).
    /// Only a store written under higher limits meets it. The purge then waits: it stays in progress,
    /// its text hidden on every read and still stored, and nothing is switched. **Keep what is
    /// staged**: once the document is opened with the limit raised, the job goes on from it.
    ///
    /// Then every record below [`ArchivePurgeStaging::scanned_through`] is scanned again and its
    /// staged outcome held against it, byte for byte. So nothing staged is taken on trust: not a
    /// row that was lost (it would read as a record with nothing to erase), nor one sealed for
    /// this place by another purge. It also rebuilds what the rest of the scan needs, the new tags
    /// a later compaction marker of the same generation lists among it. One outcome that is
    /// missing, damaged or another's, or more staged than the archive holds, starts the scan over
    /// (`0`). A failure of the host's own staging store is returned as it is
    /// ([`ArchiveError::Store`]).
    ///
    /// Off the document's lock, one archived record in memory at a time and its staged outcome;
    /// `cancel` is polled before each archived record and each record inside it (`MPCE-E1082`).
    /// After any error the job is back at the first record: call this again before a step.
    pub fn verify_or_reset_staging(
        &mut self,
        archive: &dyn ArchiveStore,
        staging: &dyn ArchivePurgeStaging,
        cancel: &CutCancel,
    ) -> Result<u64, ArchiveError> {
        self.restart();
        let r = &self.rewriter;
        exactly_anchored(&r.key, &r.line, &r.limits, &self.anchor, archive, cancel)?;
        self.judge(archive, cancel)?;
        match self.scan_staged(archive, staging, cancel) {
            Ok(true) => {}
            Ok(false) => self.restart(),
            Err(e) => {
                self.restart();
                return Err(e);
            }
        }
        Ok(self.scan.next)
    }

    /// Asked once a job, before its first record is scanned: every record of either store, at the
    /// most purges can make of it (`store::purge_room`), is within the limits in force, so nothing
    /// the job writes meets a limit. Else `MPCE-E1089` (`Refusal::PurgeNeedsLimit`, `started: true`),
    /// after the whole archive was read, so the size it names is enough for all of it.
    ///
    /// Only a limit lowered since the records were written is refused: each was written with that
    /// room. Each archived record is decoded once more for it.
    fn judge(
        &mut self,
        archive: &dyn ArchiveStore,
        cancel: &CutCancel,
    ) -> Result<(), ArchiveError> {
        if self.judged {
            return Ok(());
        }
        let r = &self.rewriter;
        let mut needs = Needs {
            record: self.live_needs,
            archive_record: seal_at_most(self.anchor.records),
        };
        for i in 0..self.anchor.records {
            cancel.poll().map_err(refused)?;
            let bytes = bytes_at(archive, i)?;
            let read = verified(&r.key, &r.line, &r.limits, i, &bytes);
            let (body, _) = read.ok_or(ArchiveRefusal::SegmentMac)?;
            // a purge seal holds nothing a purge erases
            if let ArchiveBody::Segment(s) = body {
                let one = piece_needs(bytes.len(), &s.records, &r.limits, cancel)?;
                needs.record = needs.record.max(one.record);
                needs.archive_record = needs.archive_record.max(one.archive_record);
            }
        }
        within(needs, &r.limits, true).map_err(refused)?;
        self.judged = true;
        Ok(())
    }

    /// Every staged record scanned again, and whether each came out as it was staged.
    fn scan_staged(
        &mut self,
        archive: &dyn ArchiveStore,
        staging: &dyn ArchivePurgeStaging,
        cancel: &CutCancel,
    ) -> Result<bool, ArchiveError> {
        let through = staging.scanned_through();
        if through > self.anchor.records {
            return Ok(false);
        }
        while self.scan.next < through {
            let staged = staging.read_staged(ArchiveIndex(self.scan.next))?;
            let same = match (self.step_archive_record(archive, cancel)?, staged) {
                (ArchiveRecordOutcome::Clean { .. }, None) => true,
                (ArchiveRecordOutcome::Rewritten { record, .. }, Some(staged)) => {
                    record.as_bytes() == staged.as_slice()
                }
                _ => false,
            };
            if !same {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Back to the first record.
    fn restart(&mut self) {
        self.rewriter.restart();
        self.scan = Scan::new();
    }

    /// Scan the next archived record ([`ArchivePurgeJob::next_archive_index`]) and, when it holds
    /// something the purge erases, make its replacement, sealed for its place. The host persists
    /// the outcome and `scanned_through`, one more than the record's index, in one transaction of
    /// its own, with no lock on the document. The archive itself is not written before the switch.
    ///
    /// A record whose own MAC doesn't verify for its place is `MPCE-E1046`. `cancel` is polled
    /// before the record, before each record inside it and before it is sealed (`MPCE-E1082`). On
    /// any error the job hasn't moved: the same call can be made again. A failure of the host's
    /// archive store is returned as it is ([`ArchiveError::Store`]). Once every record is scanned,
    /// a further call is [`ArchiveStoreError::Io`].
    ///
    /// **Every record keeps its place.** A later archived generation's record 0 holds how many
    /// records the archive had before it, so a rewrite never adds one. One written within the limits
    /// in force always fits them rewritten.
    ///
    /// **A lowered limit.** The first call asks whether every record of both stores is within
    /// `Limits::record_bytes` and `Limits::archive_record_bytes` at the most purges can make of it
    /// ([`ArchivePurgeJob::verify_or_reset_staging`] has asked it already, where it was called): it is
    /// `MPCE-E1089` as told there, with nothing staged for any record and the job where it was.
    pub fn step_archive_record(
        &mut self,
        archive: &dyn ArchiveStore,
        cancel: &CutCancel,
    ) -> Result<ArchiveRecordOutcome, ArchiveError> {
        cancel.poll().map_err(refused)?;
        let i = self.scan.next;
        if i >= self.anchor.records {
            return Err(ArchiveStoreError::io("every archived record is scanned").into());
        }
        self.judge(archive, cancel)?;
        let Turned {
            body,
            changed,
            mac,
            turn,
        } = self
            .rewriter
            .turn(i, &bytes_at(archive, i)?, Some(cancel))?;
        cancel.poll().map_err(refused)?;
        let r = &self.rewriter;
        let index = ArchiveIndex(i);
        let (outcome, new_mac) = if changed {
            let (record, new_mac) = seal_body(&r.key, &r.line, &r.limits, i, body)?;
            (ArchiveRecordOutcome::Rewritten { index, record }, new_mac)
        } else {
            (ArchiveRecordOutcome::Clean { index }, mac)
        };
        // all of it is made: the scan moves on
        self.scan.stored_mac = archive_chain_next(&r.key, &self.scan.stored_mac, &mac);
        self.scan.anchor_mac = archive_chain_next(&r.key, &self.scan.anchor_mac, &new_mac);
        if changed {
            self.scan.dirty.push(i);
        }
        self.scan.next = i.saturating_add(1);
        self.rewriter.take(turn, changed);
        Ok(outcome)
    }

    /// Step (b)'s end, once [`ArchivePurgeJob::next_archive_index`] is `None`: seals the purge
    /// after the archive's last record, then builds the purged live generation from the job's twin
    /// and `old_generation`, the live store as it was when the job was made: its first
    /// [`ArchivePurgeJob::snapshot_record_count`] records, held stable (the host may append after
    /// them meanwhile). `old_generation` is dropped as soon as they are read.
    ///
    /// With records left to scan it is [`ArchiveStoreError::IndexMismatch`] (the next one, and the
    /// archive's end); `MPCE-E1046` when the records scanned weren't the ones the live store names;
    /// `MPCE-E1082` once cancelled; `MPCE-E1089` as the scan's. `old_generation` is held to the
    /// records the document took: one missing is `MPCE-E561`, one that isn't the record taken is
    /// refused as a load refuses it. Nothing is written on any error, and what the host staged
    /// stays good for a job made again. A record the host's store gives `None` for is
    /// `MPCE-E561` too: the host checks its own store first, and the purge stays hidden, is never
    /// erased, and finishes when it is resumed after the read works again.
    pub fn finish_build<R: RecordSource>(
        self,
        old_generation: R,
        cancel: &CutCancel,
    ) -> Result<EncodedArchivePurge, ArchiveError> {
        let scanned = self.scanned(cancel)?;
        EncodedArchivePurge::build(
            self.doc,
            self.head.target_purge_epoch,
            self.snapshot_records,
            scanned,
            old_generation,
            cancel,
        )
    }

    /// The scan's result: the purge seal, sealed for the place after the last record, and the
    /// anchor of the purged archive. Every record is scanned, else it is
    /// [`ArchiveStoreError::IndexMismatch`] (the next one to scan, and the archive's end). The
    /// records scanned must be the ones the live store names, by the chain over their MACs as they
    /// were read (`MPCE-E1046`): a valid record of this store swapped in since the check is never
    /// sealed into the purged archive.
    pub(crate) fn scanned(&self, cancel: &CutCancel) -> Result<ScannedArchive, ArchiveError> {
        cancel.poll().map_err(refused)?;
        let end = ArchiveIndex(self.anchor.records);
        if let Some(next) = self.next_archive_index() {
            return Err(ArchiveStoreError::index_mismatch(next, end).into());
        }
        // the live store's records again, O(1): its build finds the room they need, by this alone
        let live = Needs {
            record: self.live_needs,
            ..Needs::default()
        };
        within(live, &self.rewriter.limits, true).map_err(refused)?;
        if !same(&self.scan.stored_mac, &self.anchor.anchor_mac) {
            return Err(ArchiveRefusal::SegmentMac.into());
        }
        let r = &self.rewriter;
        let body = ArchiveBody::PurgeSeal(PurgeSealBody {
            purge_epoch: self.head.target_purge_epoch,
            purge_at: self.purge_at,
            rewritten: self.scan.dirty.clone(),
        });
        let (seal, mac) = seal_body(&r.key, &r.line, &r.limits, end.0, body)?;
        let anchor = AnchorExt {
            records: end.0.saturating_add(1),
            purge_epoch: self.head.target_purge_epoch,
            purge_at: self.purge_at.get(),
            anchor_mac: archive_chain_next(&r.key, &self.scan.anchor_mac, &mac),
            ..self.anchor
        };
        Ok(ScannedArchive {
            seal,
            anchor,
            rewritten: self.scan.dirty.len() as u64,
        })
    }
}
