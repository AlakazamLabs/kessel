//! The store's half of finishing an archiving purge (feature
//! `unstable-history-archive`): the purged generation written from the old one's records, the
//! catch-up's re-seal and take, and the install. The document's half is `engine_archive_finish.rs`.
//!
//! The records are read as stored (`Store::read_entry`, what `Store::read_raw` reads), never
//! through the mask of the purges in progress: what is rewritten, and what a queued purge has yet
//! to erase, is the stored bytes' to say.

use super::{
    check, crc_of, found_version, is_stamped, part_in_order, purge, purge_room, purge_targets_of,
    CarriedLink, ForkProof, Links, Mode, Mutant, OldChainWalk, PartsRead, ReplayKept, RetiredIndex,
    Store, SwapInstalled, SwapResealed, TailSeal, Taken,
};
use crate::codec::format::RecordIndex;
use crate::codec::{encode, AnchorExt, Record, RecordBody};
use crate::history::{CutCancel, RecordSource};
use crate::refusal::Refusal;
use crate::{ApplyPos, Canonical};

/// A purge a store took: the position of its change record, and its targets.
pub(crate) type TakenPurge = (ApplyPos, purge::Targets);

/// How many records the rewrite of a generation reads between two polls of its cancel.
const POLL_RECORDS: u64 = 64;

/// The purged generation's records ([`Store::purged_generation`]).
pub(crate) struct PurgedGeneration {
    /// Record 0, then every kept record in order, sealed under the new chain.
    pub(crate) records: Vec<Canonical>,
    /// The index of the old generation's latest S record (0: none), and its index here.
    pub(crate) s_from: u64,
    pub(crate) s_record: u64,
}

/// The parts of a purge in progress a catch-up is part way through (none between two purges).
#[derive(Default)]
pub(crate) struct PurgeParts(Option<PartsRead>);

impl PurgeParts {
    /// Whether a purge's parts began and its last hasn't come.
    pub(crate) fn unfinished(&self) -> bool {
        self.0.is_some()
    }
}

/// The live log records of a store whose purges may need more than its limit (`Store::log_over`).
/// Two numbers, so a store holds no list: after a cut that keeps only some of them, `most` may be
/// one the cut dropped, which is enough all the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LogOver {
    /// The last one's index.
    last: u64,
    /// The largest of their ceilings.
    most: u64,
}

impl LogOver {
    /// What is left of them after a cut that keeps the records from `n` on, as records `base` on.
    pub(super) fn after_cut(self, n: u64, base: u64) -> Option<LogOver> {
        let last = self.last.checked_sub(n)?.saturating_add(base);
        Some(LogOver { last, ..self })
    }
}

impl Store {
    /// The old generation, this store's first `upto` records read from `old`, without the content
    /// of the finished purge (`epoch`, `targets`): a fresh record 0 naming `anchor`, then each
    /// record with the targets' content and digests erased, sealed again for its new place under
    /// the new chain. Left out: the finished purge's own records in progress (every `0x09` part of
    /// `epoch`) and the compaction markers (`0x03`: they list records of the old generation by
    /// index and tag). A later purge's `0x09` parts stay as they were. Each record's MAC is
    /// verified under the old chain first (`MPCE-E575`, `MPCE-E567`), so nothing unverified is
    /// sealed. `cancel` is polled every [`POLL_RECORDS`] records. This store is unchanged.
    pub(crate) fn purged_generation(
        &self,
        old: &dyn RecordSource,
        anchor: &AnchorExt,
        (epoch, targets): (u64, &purge::Targets),
        upto: u64,
        cancel: &CutCancel,
    ) -> Result<PurgedGeneration, Refusal> {
        if upto != self.index.len() as u64 || !self.stamped() {
            return Err(Refusal::Invariant {
                name: "a purge's copy of the document holds the records its build reads",
            });
        }
        let key = self.mac_key.as_ref().ok_or(Refusal::StoreSecretMissing)?;
        crate::archive::may_follow(&self.header, anchor)?;
        let header = crate::archive::naming(self.header.clone(), anchor);
        let head = Record::new(self.epoch, RecordBody::Header(header.clone()));
        let record0 = encode::record(&head, &self.limits).map_err(Refusal::Decode)?;
        let mut links = Links::of(Some(key), is_stamped(&header), record0.as_bytes()).ok_or(
            Refusal::Invariant {
                name: "a stamped-log store has a chain",
            },
        )?;
        let (old_chain, mut old_link) = (self.swap_chain(), CarriedLink::default());
        let mut records = vec![record0];
        // the latest S record so far: its index in the old generation and here
        let mut s = (0u64, 0u64);
        for j in 1..upto {
            if j.is_multiple_of(POLL_RECORDS) {
                cancel.poll()?;
            }
            let record = RecordIndex(j);
            let (mut rec, entry) = self.read_entry(old, j as usize)?;
            let chained = match &rec.body {
                RecordBody::StampedLog { .. }
                | RecordBody::Stable { .. }
                | RecordBody::PurgePending(_)
                | RecordBody::Compaction { macs: Some(_), .. } => true,
                RecordBody::Checkpoint(_)
                | RecordBody::StructuredCheckpoint(_)
                | RecordBody::CheckpointPart(_) => false,
                // no other kind is in a stamped-log store
                _ => return Err(Refusal::RecordKindMismatch { record }),
            };
            if chained {
                let link = old_chain.link_before(Some(key), j, &mut old_link);
                if !self.stamped_mac_ok_under(j, &entry, link) {
                    return Err(Refusal::RecordMac { record });
                }
            } else {
                self.verify_mac(record, &entry)?;
            }
            match &rec.body {
                RecordBody::Compaction { .. } => continue,
                RecordBody::PurgePending(b) if b.target_purge_epoch == epoch => continue,
                _ => {}
            }
            let at = records.len() as u64;
            if let RecordBody::StampedLog { stable, .. } = &mut rec.body {
                if stable.0 != s.0 {
                    return Err(Refusal::SIndexInvalid { record });
                }
                stable.0 = s.1;
            }
            if matches!(rec.body, RecordBody::Stable { .. }) {
                s = (j, at);
            }
            purge::erase_record(&mut rec, targets);
            let before = at.saturating_sub(1);
            links.advance(key, before);
            let link = Some(links.at(key, before));
            let sealed = if matches!(rec.body, RecordBody::PurgePending(_)) {
                let open = encode::record(&rec, &self.limits).map_err(Refusal::Decode)?;
                self.seal_stamped_under(open, link)?
            } else {
                // a checkpoint at the graph section's version it was stored at, as a purge's
                // rewrite keeps it, within the room its writer kept for it
                let sealed = self.seal_at_version(&rec, link, found_version(&entry)?);
                purge_room::kept_by_purge(&rec, sealed, &self.limits)?
            };
            records.push(sealed);
        }
        if s.0 != self.s_record {
            return Err(Refusal::Invariant {
                name: "a generation's latest S record is the one its store holds",
            });
        }
        Ok(PurgedGeneration {
            records,
            s_from: s.0,
            s_record: s.1,
        })
    }

    /// The finished purge (the first in progress, which must be `epoch`) taken off this store, a
    /// copy a build owns: what stays pending is the later purges' targets.
    pub(crate) fn end_head_purge(&mut self, epoch: u64) -> Result<(), Refusal> {
        if self.pending_purges.first().map(|p| p.target_purge_epoch) != Some(epoch) {
            return Err(Refusal::Invariant {
                name: "a purge's build is of the first purge in progress",
            });
        }
        self.pending_purges.remove(0);
        self.pending = named_by(&self.pending_purges);
        Ok(())
    }

    /// Record 1's ceiling as the load or the adoption measured it (`store::purge_room`).
    pub(crate) fn ckpt_ceiling(&self) -> Option<u64> {
        self.ckpt_ceiling
    }

    /// The load's look at record `i` of a store that keeps an archive, `rec` as stored in `entry`:
    /// a log record whose ceiling is over the limit in force is noted for [`Store::purge_needs`].
    /// Nothing is refused for it. A record is measured only when it could be over: purges make at
    /// most two and a half times its length of it, and 64 bytes (its writer's rule, `erase_room`).
    pub(super) fn note_log_ceiling(
        &mut self,
        i: u64,
        rec: &Record,
        entry: &[u8],
    ) -> Result<(), Refusal> {
        let limit = self.limits.record_bytes as u64;
        let near = (entry.len() as u64).saturating_mul(3).saturating_add(64) > limit;
        if !near
            || !matches!(
                rec.body,
                RecordBody::Log { .. } | RecordBody::StampedLog { .. }
            )
        {
            return Ok(());
        }
        let ceiling = purge_room::ceiling_of(entry, &self.limits)?;
        if ceiling > limit {
            let most = self.log_over.map_or(ceiling, |o| o.most.max(ceiling));
            self.log_over = Some(LogOver { last: i, most });
        }
        Ok(())
    }

    /// The longest record purges can make of this store's, as far as it is over the limit in force:
    /// record 1's ceiling, and the log records' the load noted. A log record written since has its
    /// room. No record is read.
    pub(crate) fn purge_needs(&self) -> u64 {
        let logs = self.log_over.map_or(0, |o| o.most);
        logs.max(self.ckpt_ceiling.unwrap_or(0))
    }

    /// The widest numbers of this store's document, O(1).
    fn widest(&self) -> purge_room::Widest {
        let vb = crate::graph::metering::varint_bytes;
        let g = &self.graph;
        // every seq is below its agent's event count, so below `events`
        purge_room::Widest {
            id: vb(g.max_agent).saturating_add(vb(g.events)),
            len: vb(g.events),
            agents: g.agents.len() as u64,
        }
    }

    /// The changes a checkpoint of this document lists, compacted ones left out: their events, and
    /// whether some are in S already, which a later cut may compact though S moves no more.
    /// O(those changes), asked only where a checkpoint is measured.
    fn listed(&self) -> (u64, bool) {
        let (mut events, mut waiting) = (0u64, false);
        for (_, l) in self.graph.agents.iter() {
            for e in l.entries.iter() {
                events = events.saturating_add(e.len);
                waiting |= e.start < l.stable;
            }
        }
        (events, waiting)
    }

    /// Record `i`, `rec`, taken: a checkpoint (record 1 and its parts) starts the sums anew, any
    /// other record adds to them ([`purge_room::Grown`]).
    pub(super) fn note_grown(&mut self, i: u64, rec: &Record) {
        let measured = matches!(
            rec.body,
            RecordBody::Checkpoint(_)
                | RecordBody::CheckpointHead(_)
                | RecordBody::StructuredCheckpoint(_)
                | RecordBody::CheckpointPart(_)
        );
        if i <= self.ckpt_records.max(1) && measured {
            let vb = crate::graph::metering::varint_bytes;
            let epoch = vb(self.epoch.get()).saturating_sub(vb(rec.header.epoch.get()));
            // the part size it was cut at is in record 1
            let part = match &rec.body {
                RecordBody::StructuredCheckpoint(c) => c.parts.as_ref().map_or(0, |p| p.part_bytes),
                _ => self.ckpt_grown.part(),
            };
            self.ckpt_grown = purge_room::Grown::at(self.listed(), epoch, part);
        } else {
            let w = self.widest();
            self.ckpt_grown.took(&rec.body, &w);
        }
    }

    /// The sums as a cut of this document at the part size `part` keeps them; `compacted`: its
    /// checkpoint lists no change (single-replica mode's form).
    pub(crate) fn grown_at_cut(&self, compacted: bool, part: u64) -> purge_room::Grown {
        let listed = if compacted { (0, false) } else { self.listed() };
        self.ckpt_grown.cut(listed, part)
    }

    /// At least the ceiling of the checkpoint a cut would write now, from the one measured at the
    /// last cut or load; `None` on a store that keeps no archive, where none is. O(1); `prefix`
    /// and `roots` as [`purge_room::Grown::bound`] takes them, `s` but for whether the measured
    /// checkpoint took more than one record, which this store knows.
    pub(crate) fn ceiling_bound(
        &self,
        prefix: u64,
        roots: u64,
        mut s: purge_room::Sections,
    ) -> Option<u64> {
        let measured = self.ckpt_ceiling?;
        s.in_parts = self.ckpt_records > 1;
        let w = self.widest();
        Some(self.ckpt_grown.bound(measured, &w, prefix, roots, &s))
    }

    /// What this copy of the document knows of it (`Doc::twin`): what the stage holds the live
    /// document against ([`Store::purge_check_proof`]).
    pub(crate) fn fork_proof(&self) -> Option<ForkProof> {
        self.forked
    }

    /// An archiving purge's catch-up step: [`Store::swap_reseal`], taking a purge in progress
    /// (record kind `0x09`) too.
    pub(crate) fn purge_reseal(
        &self,
        old: &dyn RecordSource,
        old_chain: OldChainWalk<'_>,
        j: u64,
        links: Option<&mut Links>,
        at: u64,
        s_map: &dyn Fn(u64) -> Option<u64>,
    ) -> Result<SwapResealed, Refusal> {
        self.reseal_taken(old, old_chain, j, links, at, s_map, true)
    }

    /// An archiving purge's replay step on the purged generation's store: record `i`, a catch-up or
    /// delta record this store's chain re-sealed, taken as a load's pass takes it
    /// ([`Store::swap_take`]), a purge's change record and a purge in progress included. The
    /// purge's earlier content stays in this generation until its own switch, as the load that
    /// finds its `0x09` leaves it; a purge in progress's parts are checked in order as a load
    /// checks them (`MPCE-E563`), and at the last its targets are hidden. `MPCE-E568` on another
    /// kind of record. On a refusal this copy is part-taken: the caller drops it.
    pub(crate) fn purge_swap_take(
        &mut self,
        i: u64,
        sealed: &Canonical,
        parts: &mut PurgeParts,
        src: &dyn RecordSource,
    ) -> Result<Record, Refusal> {
        if self.index.len() as u64 != i {
            return Err(check(i));
        }
        let bytes = sealed.as_bytes();
        let mut it = self.decode_entry(i as usize, bytes, false)?.into_iter();
        let rec = match (it.next(), it.next()) {
            (Some(r), None) => r,
            _ => return Err(check(i)),
        };
        let fin = match &rec.body {
            // nothing but its next part follows an unfinished one
            RecordBody::Log { .. } | RecordBody::StampedLog { .. } | RecordBody::Stable { .. } => {
                if parts.unfinished() {
                    return Err(check(i));
                }
                false
            }
            RecordBody::PurgePending(b) => {
                if !part_in_order(&mut parts.0, self, i, b) {
                    return Err(check(i));
                }
                b.final_part
            }
            _ => return Err(Refusal::CutPurgePending),
        };
        // the live document took this purge: its targets were found inserted then (S7 doesn't ask:
        // it comes after the anchor's `purge_at`)
        self.text_note.taken_before = purge_targets_of(&rec.body).is_some();
        let kept = rec.clone();
        self.take(
            i,
            rec,
            bytes.len() as u64,
            Taken::Read(crc_of(bytes), TailSeal::bytes(bytes)),
            Mutant::NONE,
            Mode::Load,
            src,
        )?;
        // as after a load's pass: nothing kept for a second pass
        self.replay_decoded = ReplayKept::default();
        self.end_text_note();
        if fin {
            if let Some(p) = parts.0.take() {
                let pending = crate::archive::PendingPurge::of(p.epoch, &p.targets);
                self.take_pending_purge(pending, &p.targets);
            }
        }
        Ok(kept)
    }

    /// Whether a purge's build is this store's (`MPCE-E188` otherwise): made from this document,
    /// no generation installed since, and for the first purge in progress.
    pub(crate) fn purge_check_proof(&self, proof: &ForkProof, epoch: u64) -> Result<(), Refusal> {
        let ours = proof.replica == self.graph.replica
            && proof.adopted == self.adopted
            && proof.records <= self.index.len()
            && self.pending_purges.first().map(|p| p.target_purge_epoch) == Some(epoch);
        if ours {
            Ok(())
        } else {
            Err(Refusal::WrongReplica)
        }
    }

    /// Whether this store keeps a history archive (record 0's required bit 6).
    pub(crate) fn keeps_archive(&self) -> bool {
        self.header.required & crate::codec::format::FEATURE_REQUIRED_HISTORY_ARCHIVE != 0
    }

    /// A purge's change record taken at `at`: kept beside its position, on an archiving store.
    pub(crate) fn note_purge(&mut self, at: ApplyPos, targets: &purge::Targets) {
        if self.keeps_archive() {
            self.purges_taken.push((at, targets.clone()));
        }
    }

    /// The position record 0's anchor names (`AnchorExt::purge_at`; 0 with no anchor): every purge
    /// taken at or below it is finished.
    pub(super) fn finished_through(&self) -> ApplyPos {
        let anchor = crate::archive::live_anchor(&self.header).ok().flatten();
        ApplyPos::from_stored(anchor.map_or(0, |a| a.purge_at))
    }

    /// The targets of the finished purges whose change records this generation holds
    /// ([`finished_of`]).
    fn finished_targets(&self) -> purge::Targets {
        finished_of(&self.purges_taken, self.finished_through())
    }

    /// A purge's `targets` less what a finished purge of this generation erased already: what an
    /// archiving store hides and has yet to finish once it takes that purge.
    pub(super) fn unfinished(&self, targets: purge::Targets) -> purge::Targets {
        if !self.keeps_archive() {
            return targets;
        }
        purge::targets_minus(targets, self.finished_targets())
    }

    /// What the anchor's `purge_at` is once the first purge in progress is finished: the apply position
    /// of the last `TextPurge` whose targets that purge's epoch, or an earlier one, names, and before
    /// any `TextPurge` that only a later epoch names. It stops before one that nothing names yet too.
    /// So a second purge of the first one's text behind a queued purge waits for that one, and an
    /// ordinary change moves it nowhere. Never below the anchor's.
    pub(crate) fn head_purge_at(&self) -> ApplyPos {
        let through = self.finished_through();
        let mut named = self.finished_targets();
        let head = named_by(self.pending_purges.get(..1).unwrap_or_default());
        add_all(&mut named, &head);
        self.purges_taken
            .iter()
            .filter(|(at, _)| *at > through)
            .take_while(|(_, t)| purge::targets_minus(t.clone(), named.clone()).is_empty())
            .last()
            .map_or(through, |(at, _)| *at)
    }

    /// What the purges this store took erase and nothing names yet ([`unnamed_of`]): asked of the
    /// document as it goes on and of its load alike, over what both keep, the purges taken since
    /// the checkpoint, each with its position, the anchor's `purge_at` and the purges in progress.
    pub(crate) fn unnamed_targets(&self) -> purge::Targets {
        let named = named_by(&self.pending_purges);
        unnamed_of(&self.purges_taken, self.finished_through(), named)
    }

    /// A load's last step on an archiving store: a purge it holds that nothing names yet
    /// ([`Store::unnamed_targets`]) is hidden and stays pending, as before the load, whether the
    /// live records still hold its content or only the archive may, which a load doesn't read.
    /// [`Store::purges_named`] refuses (`MPCE-E568`) until `HistoryArchive::start_rewrite_after`
    /// names it.
    pub(crate) fn hide_unnamed_purges(&mut self) {
        let unnamed = self.unnamed_targets();
        self.hide_purged(&unnamed);
    }

    /// `targets` hidden as an applied purge's are: pending (every record read back is erased of
    /// them), and the content digests of the changes holding them erased.
    pub(crate) fn hide_purged(&mut self, targets: &purge::Targets) {
        for first in purge::changes_holding(&self.graph, targets) {
            self.graph.erase_digest(first);
        }
        for t in targets.values().flatten() {
            let first = crate::graph::RawId::new(t.start.agent.get(), t.start.seq.get());
            if self.graph.compacted(first) {
                self.graph.erase_prefix_content(first.agent);
            }
        }
        add_all(&mut self.pending, targets);
    }

    /// Whether nothing this store applied is left to name (`MPCE-E568` otherwise: a relayed purge
    /// was applied and `HistoryArchive::start_rewrite_after` hasn't named it yet, so no purged
    /// generation would erase its targets). A purge of what a finished purge of this generation
    /// erased leaves nothing: neither store holds it.
    pub(crate) fn purges_named(&self) -> Result<(), Refusal> {
        if self.unnamed_targets().is_empty() {
            Ok(())
        } else {
            Err(Refusal::CutPurgePending)
        }
    }

    /// Step (c)'s install, after every check: `new`, the caught-up purged generation's store, in
    /// place of this one, as [`Store::swap_stage_install`] installs a cut's. Its own fields stand
    /// but for the live ones: the count of generations taken (one more), the last purge's position,
    /// the load raise, the planted bug and the graph's live fields. The position through which no
    /// digest is owed is `new`'s: it was loaded, and owes what its records say. It isn't a fork's
    /// store any more: its records are no parent's. The replaced graph and index come back, for the
    /// host to drop off the edit path.
    pub(crate) fn purge_install(&mut self, mut new: Store) -> SwapInstalled {
        new.adopted = self.adopted + 1;
        new.last_purge = self.last_purge.max(new.last_purge);
        new.forked = None;
        new.load_raise = self.load_raise;
        new.write_mutant = std::mem::replace(&mut self.write_mutant, Mutant::NONE);
        new.cut_anchor = std::sync::Mutex::default();
        new.graph.carry_live(&self.graph);
        new.sync_pset_key();
        new.tail = new.tail.map(TailSeal::unloaded);
        let replaced = std::mem::replace(self, new);
        (replaced.graph, RetiredIndex(replaced.index))
    }
}

/// The targets the purges in progress `purges` name, as one set.
pub(super) fn named_by(purges: &[crate::archive::PendingPurge]) -> purge::Targets {
    let mut named = purge::Targets::new();
    for s in purges.iter().flat_map(|p| &p.spans) {
        purge::add_runs(
            named.entry(s.root.clone()).or_default(),
            s.runs.iter().copied(),
        );
    }
    named
}

/// The targets of the finished purges among `taken`, the purges a generation holds: those at or
/// below `through`, its anchor's `purge_at`. Their `0x09`s are gone, and a later purge's `0x09`
/// leaves out what one of them named, so this is the only place that says those targets were named.
/// A cut ends them: it drops the generation's records.
fn finished_of(taken: &[TakenPurge], through: ApplyPos) -> purge::Targets {
    let mut out = purge::Targets::new();
    for (_, t) in taken.iter().filter(|(at, _)| *at <= through) {
        add_all(&mut out, t);
    }
    out
}

/// What the purges `taken` after `through` erase that nothing names: not a purge in progress
/// (`named`) and not a finished one of the same generation ([`finished_of`]). The one answer to
/// "is a purge left to name", for the document as it goes on, for its load, and for a reader of the
/// archive, which has the records alone.
pub(crate) fn unnamed_of(
    taken: &[TakenPurge],
    through: ApplyPos,
    mut named: purge::Targets,
) -> purge::Targets {
    let mut left = purge::Targets::new();
    for (_, t) in taken.iter().filter(|(at, _)| *at > through) {
        add_all(&mut left, t);
    }
    if left.is_empty() {
        return left;
    }
    add_all(&mut named, &finished_of(taken, through));
    purge::targets_minus(left, named)
}

/// What every read of an archive reader hides, for a reader that has no document
/// (`pending_purge_mask`): `bodies` are the live records in order, `through` their anchor's
/// `purge_at`. The targets the purges in progress name (their `0x09`s), and what the purges taken
/// after `through` erase that nothing names ([`unnamed_of`]), as the document and its load have
/// them. A `0x09` without its last part never happened, as a load has it; a finished purge's
/// targets are erased from both stores already. IDs only.
pub(crate) fn pending_mask(
    through: ApplyPos,
    bodies: impl Iterator<Item = Result<RecordBody, Refusal>>,
) -> Result<purge::Targets, Refusal> {
    let mut taken: Vec<TakenPurge> = Vec::new();
    let (mut named, mut parts) = (purge::Targets::new(), purge::Targets::new());
    for body in bodies {
        match body? {
            RecordBody::StampedLog { at, body, .. } => {
                let targets = purge::targets_of(&body);
                if !targets.is_empty() {
                    taken.push((at, targets));
                }
            }
            RecordBody::PurgePending(part) => {
                for t in part.targets {
                    purge::add_runs(parts.entry(t.root).or_default(), t.runs);
                }
                if part.final_part {
                    add_all(&mut named, &std::mem::take(&mut parts));
                }
            }
            _ => {}
        }
    }
    let mut mask = unnamed_of(&taken, through, named.clone());
    add_all(&mut mask, &named);
    Ok(mask)
}

/// `more` added to `to`.
fn add_all(to: &mut purge::Targets, more: &purge::Targets) {
    for (root, runs) in more {
        purge::add_runs(to.entry(root.clone()).or_default(), runs.iter().copied());
    }
}
