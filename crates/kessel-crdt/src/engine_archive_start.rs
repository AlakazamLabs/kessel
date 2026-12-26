//! Step (a) of an archiving purge (feature `unstable-history-archive`): on a
//! store that keeps a history archive (record 0's required bit 6), a purge first writes its
//! change record(s) (`0x06`, `Segment::TextPurge`) and then its purge in progress (`0x09`,
//! `PurgePending`, one to [`MAX_PURGE_PENDING_PARTS`] parts) into the CURRENT generation, in one
//! short transaction. No earlier record is rewritten here: the targets stay pending in the
//! store, so every read hides them at once, and a load after a crash restores them from the
//! `0x09` records (`Doc::load`). Steps (b) and (c), which rewrite the archive and switch the
//! live store, finish it.
//!
//! The parts of one purge are sized before anything changes: a purge that would need more than
//! [`MAX_PURGE_PENDING_PARTS`] parts is `MPCE-E980` (`ChangeTooLarge`, bound
//! `"purge_pending_parts"`), with the document and the host's store unchanged; it has already
//! raised the purge-start counter ([`HistoryArchive::start_purge`]).

use super::{Doc, R};
use crate::archive::{live_anchor, ArchiveError, ArchivePurgeJob, ArchiveRefusal, HistoryArchive};
use crate::change::Change;
use crate::codec::{PurgePendingBody, PurgeTarget, MAX_PURGE_PENDING_PARTS};
use crate::erase::PurgeSpan;
use crate::history::RecordSource;
use crate::refusal::{Refusal, Remedy};
use crate::store::purge::{targets_of_spans, BeforeTake, Targets};
use crate::store::purge_room::{within, Needs};
use crate::{AgentId, Canonical};

/// A purge in progress (record kind `0x09`, `PurgePending`), as `Doc::pending_purges` lists it:
/// ids only. Its `Debug` prints its epoch and its counts, never a root name or a run.
#[non_exhaustive]
#[derive(Clone, PartialEq, Eq)]
pub struct PendingPurge {
    /// Which purge of this store it is, from 1: one past the archive anchor's `purge_epoch` for
    /// the first in progress, one past the one before it for each after.
    pub target_purge_epoch: u64,
    /// What it erases: per root, the element runs, normalized (roots ascending, runs disjoint).
    pub spans: Vec<PurgeSpan>,
}

impl std::fmt::Debug for PendingPurge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingPurge")
            .field("target_purge_epoch", &self.target_purge_epoch)
            .field("roots", &self.spans.len())
            .field(
                "runs",
                &self.spans.iter().map(|s| s.runs.len()).sum::<usize>(),
            )
            .finish()
    }
}

impl PendingPurge {
    /// `target_purge_epoch`'s purge of `targets`.
    pub(crate) fn of(target_purge_epoch: u64, targets: &Targets) -> PendingPurge {
        PendingPurge {
            target_purge_epoch,
            spans: targets
                .iter()
                .map(|(root, runs)| PurgeSpan::new(root.clone(), runs.clone()))
                .collect(),
        }
    }
}

/// Step (a)'s output on an archiving store: append [`StartedPurge::records_in_order`] to the
/// CURRENT generation of the live store in ONE transaction, before the lock is released. Opens
/// no store switch: editing goes on in this generation. Its `Debug` prints counts only.
#[non_exhaustive]
#[must_use = "append all records_in_order() to the live store in one atomic transaction before releasing the lock"]
pub struct StartedPurge {
    /// The purge's epoch, as its `0x09` records name it.
    pub target_purge_epoch: u64,
    changes: Vec<Change>,
    pending_records: Vec<Canonical>,
}

impl std::fmt::Debug for StartedPurge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StartedPurge")
            .field("target_purge_epoch", &self.target_purge_epoch)
            .field("changes", &self.changes.len())
            .field("pending_records", &self.pending_records.len())
            .finish()
    }
}

impl StartedPurge {
    /// The purge's local change(s) (`Segment::TextPurge`), in order: empty for
    /// `HistoryArchive::start_rewrite_after`. Relay each (`Change::parts`) only after Step (a)'s
    /// records are durable.
    #[must_use]
    pub fn changes(&self) -> &[Change] {
        &self.changes
    }

    /// The purge in progress: its `0x09` record(s), 1 to 256, the last marked final.
    #[must_use]
    pub fn pending_records(&self) -> &[Canonical] {
        &self.pending_records
    }

    /// Every record Step (a) made, in append order: each change's `record` (if any), then its
    /// `stable_record` (if any), then [`StartedPurge::pending_records`].
    pub fn records_in_order(&self) -> impl Iterator<Item = &Canonical> {
        self.changes
            .iter()
            .flat_map(|c| c.record.iter().chain(c.stable_record.iter()))
            .chain(self.pending_records.iter())
    }
}

/// The bytes a part's fixed fields and its frame take at most, beyond its targets: the record
/// header and checksum, the version, the epoch, the part index, the flags, both counts and the
/// MAC, rounded up.
const PART_FIXED_BYTES: usize = 128;

/// The bytes one root takes in a part at most, beyond its name: its name's length and its run
/// count.
const ROOT_BYTES: usize = 20;

/// The bytes one run takes at most: three varints.
const RUN_BYTES: usize = 30;

/// `targets` as the parts of `target_purge_epoch`'s purge in progress, each within
/// `record_bytes` by an upper bound on its encoding (roots ascending, then runs ascending across
/// the parts, as one list cut into pieces; a root's runs may go on in the next part). Past
/// [`MAX_PURGE_PENDING_PARTS`] parts: `MPCE-E980`, bound `"purge_pending_parts"`, before anything is
/// taken.
pub(crate) fn pending_parts(
    target_purge_epoch: u64,
    targets: &Targets,
    record_bytes: usize,
) -> R<Vec<PurgePendingBody>> {
    let too_large = || Refusal::ChangeTooLarge {
        bound: "purge_pending_parts",
        over: None,
        remedy: Remedy::NotApplicable,
    };
    let room = record_bytes.saturating_sub(PART_FIXED_BYTES);
    let mut parts: Vec<Vec<PurgeTarget>> = vec![Vec::new()];
    let mut used = 0usize;
    for (root, runs) in targets {
        let root_cost = ROOT_BYTES.saturating_add(root.len());
        if root_cost.saturating_add(RUN_BYTES) > room {
            return Err(too_large());
        }
        for run in runs {
            let open = parts
                .last()
                .and_then(|p| p.last())
                .is_some_and(|t: &PurgeTarget| t.root == *root);
            let cost = RUN_BYTES.saturating_add(if open { 0 } else { root_cost });
            if used.saturating_add(cost) > room {
                parts.push(Vec::new());
                used = 0;
                if parts.len() as u64 > MAX_PURGE_PENDING_PARTS {
                    return Err(too_large());
                }
            }
            let part = parts.last_mut().ok_or(Refusal::Invariant {
                name: "a purge in progress has a part",
            })?;
            match part.last_mut() {
                Some(t) if t.root == *root => {
                    t.runs.push(*run);
                    used = used.saturating_add(RUN_BYTES);
                }
                _ => {
                    part.push(PurgeTarget {
                        root: root.clone(),
                        runs: vec![*run],
                    });
                    used = used.saturating_add(RUN_BYTES).saturating_add(root_cost);
                }
            }
        }
    }
    let k = parts.len() as u64;
    Ok(parts
        .into_iter()
        .enumerate()
        .map(|(i, targets)| PurgePendingBody {
            target_purge_epoch,
            part_index: i as u64,
            final_part: i as u64 + 1 == k,
            targets,
            branches: Vec::new(),
        })
        .collect())
}

impl Doc {
    /// Step (a)'s checks every entry asks first, in the spec's order: usable (`MPCE-E990`), an
    /// archiving store (`MPCE-E1088`), the host's store holds the S record (`MPCE-E580`) and is
    /// this document's (`MPCE-E1018`), and no store switch open (`MPCE-E584`).
    fn start_checks(&self, live: &dyn RecordSource) -> R<()> {
        self.alive()?;
        if !self.keeps_archive() {
            return Err(Refusal::ArchiveNotStarted);
        }
        self.store.s_record_held(live)?;
        self.store.head_held(live)?;
        self.sr_store_current(live)?;
        self.switch_held()
    }

    /// `parts` appended as this store's next records, and the purge in progress kept (its
    /// targets pending). After the purge's own records, so a failure is the commit's
    /// (`Doc::committed`: the document is poisoned, never out of step with the host's store).
    fn take_pending_parts(
        &mut self,
        target_purge_epoch: u64,
        parts: Vec<PurgePendingBody>,
        targets: &Targets,
        live: &dyn RecordSource,
    ) -> R<Vec<Canonical>> {
        self.committed(|d| {
            let mut records = Vec::with_capacity(parts.len());
            for p in parts {
                records.push(d.store.append_purge_pending(p, live)?);
            }
            d.store
                .take_pending_purge(PendingPurge::of(target_purge_epoch, targets), targets);
            Ok(records)
        })
    }

    /// [`HistoryArchive::prepare_pending_purge`] on this document, as an [`ArchiveRefusal`].
    fn pending_purge_job(&self) -> Result<Option<ArchivePurgeJob>, ArchiveRefusal> {
        let ready = || -> R<()> {
            self.alive()?;
            self.sr_s_at_head()?;
            if !self.keeps_archive() {
                return Err(Refusal::ArchiveNotStarted);
            }
            self.switch_held()?;
            if !self.store.has_mac_key() {
                return Err(Refusal::StoreSecretMissing);
            }
            // MPCE-E568: a relayed purge applied and not named by a purge in progress yet, asked
            // before "no purge in progress": its content is still stored
            self.store.purges_named()
        };
        ready().map_err(ArchiveRefusal::Read)?;
        let Some(head) = self.store.pending_purges().first() else {
            return Ok(None);
        };
        let anchor = live_anchor(self.store.header())
            .map_err(ArchiveRefusal::Read)?
            .ok_or(ArchiveRefusal::Read(Refusal::ArchiveNotStarted))?;
        if head.target_purge_epoch != anchor.purge_epoch.saturating_add(1) {
            return Err(ArchiveRefusal::Read(Refusal::Invariant {
                name: "the first purge in progress follows the last one the archive finished",
            }));
        }
        ArchivePurgeJob::new(
            self.twin(),
            head.clone(),
            self.store.head_purge_at(),
            self.store.record_count(),
            anchor,
            self.store.purge_needs(),
        )
        .map(Some)
    }

    /// [`HistoryArchive::start_purge`] on this document, as a [`Refusal`].
    fn start_archiving_purge(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        live: &dyn RecordSource,
    ) -> R<StartedPurge> {
        self.start_checks(live)?;
        // MPCE-E964, as `Engine::purge` asks it: a live read snapshot, or a holder through an
        // attached fork, would keep the content this purge hides (nothing taken)
        self.holders_released()?;
        // MPCE-E568: an applied purge nothing names yet is named first (`start_rewrite_after`). A
        // `0x09` is never written over one: the archive anchor's `purge_at` rests on it
        self.store.purges_named()?;
        if spans.is_empty()
            || spans
                .iter()
                .any(|s| s.runs.is_empty() || s.runs.iter().any(|r| r.len == 0))
        {
            return Err(Refusal::PurgeEmpty);
        }
        for s in spans {
            self.texts.get(&s.root)?;
        }
        // MPCE-E1089: the live checkpoint at its ceiling, under a limit lowered since it was written
        // (nothing taken). The live log records and the archived ones are the job's to judge
        let record = self.store.ckpt_ceiling().unwrap_or(0);
        let needs = Needs {
            record,
            ..Needs::default()
        };
        within(needs, &self.config.limits, false)?;
        let targets = targets_of_spans(spans);
        // a cut placed before now (here or through a copy: a twin, or a fork at this version,
        // detached or not) appends no piece from here on (MPCE-E1081): before the take, so no
        // piece lands while it runs
        self.purge_started();
        let epoch = self.store.next_purge_epoch();
        let record_bytes = self.config.limits.record_bytes;
        let mut parts: Option<Vec<PurgePendingBody>> = None;
        let size: &mut BeforeTake<'_> = &mut |t: &Targets| {
            parts = Some(pending_parts(epoch, t, record_bytes)?);
            Ok(())
        };
        let (changes, rewrite) = self.purge_take(by, spans, live, Some(size))?;
        // taken: a part list missing, or a record rewritten, is an engine bug (poisoned)
        let parts = match parts {
            Some(parts) if rewrite.is_empty() => parts,
            _ => {
                return self.committed(|_| {
                    Err(Refusal::Invariant {
                        name: "an archiving purge's Step (a): parts sized, nothing rewritten",
                    })
                });
            }
        };
        let pending_records = self.take_pending_parts(epoch, parts, &targets, live)?;
        Ok(StartedPurge {
            target_purge_epoch: epoch,
            changes,
            pending_records,
        })
    }

    /// [`HistoryArchive::start_rewrite_after`] on this document, as a [`Refusal`].
    fn start_archiving_rewrite(&mut self, live: &dyn RecordSource) -> R<Option<StartedPurge>> {
        self.start_checks(live)?;
        // what an applied purge left that neither a purge in progress nor a finished one names
        let fresh = self.store.unnamed_targets();
        if fresh.is_empty() {
            return Ok(None);
        }
        // as `start_archiving_purge`: no piece of a cut placed before now lands from here on
        self.purge_started();
        let epoch = self.store.next_purge_epoch();
        let parts = pending_parts(epoch, &fresh, self.config.limits.record_bytes)?;
        let pending_records = self.take_pending_parts(epoch, parts, &fresh, live)?;
        Ok(Some(StartedPurge {
            target_purge_epoch: epoch,
            changes: Vec::new(),
            pending_records,
        }))
    }
}

impl HistoryArchive {
    /// Step (a) of a local purge on a store that keeps a history archive (under the host's lock;
    /// the one record read is the unindexed checkpoint's, once, when the store's index does not
    /// cover the targets): checks, in order, usable (`MPCE-E990`), an archiving store
    /// (`MPCE-E1088`; else `Engine::purge`), the S record held (`MPCE-E580`), the host's store
    /// this document's (`MPCE-E1018`), no switch open (`MPCE-E584`), no live read snapshot and
    /// no attached fork (`MPCE-E964`, `Refusal::SnapshotsLive { live, forks, .. }`, counted as
    /// `Engine::purge` counts them: drop each fork or detach it with
    /// `Engine::into_independent`), every applied purge named (`MPCE-E568`: a relayed purge that
    /// `Engine::apply` took comes first; call [`HistoryArchive::start_rewrite_after`], append its
    /// records, then start this purge again), the spans' roots and elements known (`MPCE-E661`, the
    /// store's one definite check, `Engine::purge`'s too; the elements come after the next check), the live
    /// checkpoint within the limits in force with the room its purges may need (`MPCE-E1089`,
    /// `Refusal::PurgeNeedsLimit` with `started: false`), and then the purge in progress within 256
    /// parts
    /// (`MPCE-E980`, bound `"purge_pending_parts"`). Every refusal comes before anything changes, with
    /// one exception, the purge-start counter (below).
    /// Then the purge is applied in memory, its targets hidden on every read, and its records
    /// returned to append. Callable while an earlier purge is still in progress: this one takes
    /// the next epoch.
    ///
    /// **The purge-start counter.** It is raised after the `MPCE-E1089` check, so every refusal after
    /// that one has already raised it: `MPCE-E661` for an element; `MPCE-E561`, `MPCE-E563` or
    /// `MPCE-E1083` when the unindexed checkpoint is read for that check and doesn't read back;
    /// `MPCE-E980` at bound `"purge_pending_parts"` or at any other bound of the purge's own change;
    /// `MPCE-E997` (several writers: a wire part over a per-update limit); and `MPCE-E179`. The one
    /// effect: a cut placed before is refused `MPCE-E1081` at its next piece and is taken again. The
    /// text, the records and both stores are unchanged.
    ///
    /// **A lowered limit.** `MPCE-E1089` comes only when `Limits::record_bytes` is lower than when the
    /// store was written. Here it judges the live store's checkpoint alone, by the size measured when
    /// the document was loaded or cut: no record is read for it. The live store's log records and the
    /// archived records are the job's to judge ([`HistoryArchive::prepare_pending_purge`]), which
    /// answers `MPCE-E1089` with `started: true`: the purge is then in progress, hidden, and waits for
    /// the limit. So a size named here may be raised once more by the job.
    pub fn start_purge(
        doc: &mut Doc,
        by: AgentId,
        spans: &[PurgeSpan],
        live: &dyn RecordSource,
    ) -> Result<StartedPurge, ArchiveError> {
        doc.start_archiving_purge(by, spans, live)
            .map_err(|r| ArchiveError::Refused(ArchiveRefusal::Read(r)))
    }

    /// Step (a) of a relayed purge, right after `Engine::apply` took a `Segment::TextPurge` on a
    /// store that keeps a history archive (under the lock, `O(spans)`): `None` when nothing it
    /// applied is left to name; otherwise the purge in progress for it, to append right after
    /// the applied record in the same transaction. The same checks as
    /// [`HistoryArchive::start_purge`] up to `MPCE-E584`. It asks no `MPCE-E964` of its own:
    /// `Engine::apply` asked it before it took the purge (the same count of read snapshots and
    /// attached forks, nothing applied while one is live), and a snapshot or a fork taken after
    /// that apply reads the document already purged.
    ///
    /// Every refusal comes before anything changes, with one exception: `MPCE-E980`, bound
    /// `"purge_pending_parts"`, has already raised the purge-start counter. The one effect: a cut
    /// placed before is refused `MPCE-E1081` at its next piece and is taken again. The text, the
    /// records and both stores are unchanged.
    ///
    /// After a load it names a purge the store held with no `0x09` after it (`MPCE-E568` tells). When
    /// the store ended inside a `0x09`, first cut it back to `LoadReport::records`, then call this:
    /// before the cut it is `MPCE-E1018`, with nothing changed.
    pub fn start_rewrite_after(
        doc: &mut Doc,
        live: &dyn RecordSource,
    ) -> Result<Option<StartedPurge>, ArchiveError> {
        doc.start_archiving_rewrite(live)
            .map_err(|r| ArchiveError::Refused(ArchiveRefusal::Read(r)))
    }

    /// Step (b)'s start: the job that finishes the first purge in progress off the lock (its
    /// `target_purge_epoch` is one past the archive anchor's `purge_epoch`), or `None` with no
    /// purge in progress and none left to name. The same job right after
    /// [`HistoryArchive::start_purge`] and after a crash and `Doc::load`: a host that opens a store
    /// with a purge in progress (`Doc::has_pending_purge`) calls this and goes on. Under the host's
    /// lock, with no record read: the job keeps a copy-on-write twin of the document, and editing
    /// goes on.
    ///
    /// Checks, in order: usable (`MPCE-E990`), S at the head in single-replica mode
    /// (`MPCE-E1013`), an archiving store (`MPCE-E1088`), no switch open (`MPCE-E584`), a store
    /// secret to seal with (`MPCE-E566`), and every applied purge named by a purge in progress
    /// (`MPCE-E568`, before `None` and before an earlier purge's job): a relayed purge that
    /// `Engine::apply` took still has its content stored until it is finished too, and
    /// `Doc::has_pending_purge` doesn't tell. Call [`HistoryArchive::start_rewrite_after`], append
    /// its records, and prepare again.
    ///
    /// Then, with a purge in progress, one internal check: that purge follows the last one the
    /// archive finished. It answers `MPCE-E990` (`Refusal::Invariant`, the check named in it) and
    /// means a fault, not a step left to the host: nothing was changed. Report it, never retry it
    /// in a loop.
    ///
    /// **When a step fails.** Every call of Steps (b) and (c) answers a failure with a typed
    /// error: a cancel is `MPCE-E1082`; a staged generation that doesn't read back as the build is
    /// `MPCE-E1084`; an archived record that isn't the one the live store names is `MPCE-E1046`; a
    /// limit lowered since the records were written is `MPCE-E1089`; a failure of the host's own
    /// staging or archive store is the host's own
    /// [`ArchiveStoreError`](crate::archive::ArchiveStoreError),
    /// returned as it is; the other refusals are in each call's docs. Nothing is switched on any of
    /// them: the purge stays in progress, its text hidden on every read and still stored, so it is
    /// **not erased**. The host keeps what it staged, prepares the job again and goes on from it (a
    /// failed [`ArchivePurgeJob::finish_build`] or `EncodedArchivePurge::verify_staged` spends
    /// what it was called on). The engine keeps no count of failed tries and gives no signal after
    /// several: the host counts its own tries, tells its owner when a purge keeps failing, with
    /// the last refusal, and never shows the purge as done before Step (c)'s transaction is durable
    /// and its own cleanup is finished.
    ///
    /// **When the host's store read fails.** [`RecordSource`] has
    /// no error: a host whose store read can fail gives `None` for a record it holds. It sees
    /// `MPCE-E1084` from `EncodedArchivePurge::verify_staged` (the staged records did not load)
    /// and `MPCE-E561` from [`ArchivePurgeJob::finish_build`], `BuiltArchivePurge::catch_up` and
    /// [`HistoryArchive::stage_purge`]. It checks its own store first. The purge stays hidden, is
    /// never erased, and finishes when it is resumed after the read works again.
    pub fn prepare_pending_purge(doc: &Doc) -> Result<Option<ArchivePurgeJob>, ArchiveError> {
        Ok(doc.pending_purge_job()?)
    }
}
