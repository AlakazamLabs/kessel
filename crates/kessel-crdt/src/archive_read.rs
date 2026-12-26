//! The reads through a stored history archive: the document at a position, a named version, and the
//! changes from the first position on.
//!
//! A reader keeps what its open saw and no document bytes: the live store's anchor, the store
//! lineage, and per archive record its base, end, whether it starts a generation and its 16-byte
//! MAC. Each read asks the live store's CURRENT anchor first: the same, and
//! it loads only the generations it needs, one at a time, every record's MAC checked and equal to
//! the one the open saw, the records dropped before it answers; moved, and it judges
//! the archive against the new anchor in the open's order.
//!
//! Beside a purge that isn't finished (`pending_purge_mask`), the open takes the purge's
//! targets from the live records, IDs only, and every read erases their content from each record it
//! replays or lists, archived or live, after the record's MAC is checked: the archive purge's own
//! rewriter, in memory only. The stored bytes stay as they are until the purge's switch.

use super::purge::Rewriter;
use super::sealed::{exact, lineage_of, live_anchor, live_header, verified, Held, NO_ANCHOR};
use super::{
    base_of, body_of, kind_of, mac_key, record_taking, same, starts_purge, ApplyPos, ArchiveError,
    ArchiveIndex, ArchiveRefusal, ArchiveStore, ChangeShape, Config, Doc, Engine, Generation,
    HeldRecords, History, HistoryArchive, Kind, Lineage, NamedVersion, RecordSource, Schema,
    Segment,
};
use crate::codec::format::RecordIndex;
use crate::codec::{AnchorExt, ArchiveBody};
use crate::refusal::Refusal;
use crate::store::archive_finish::pending_mask;
use crate::store::purge::Targets;
use std::ops::Range;

/// What the open saw of one segment: no document bytes (48 bytes a record).
#[derive(Clone, Copy)]
struct Entry {
    /// Its place in the archive: a purge seal between two segments has no entry.
    at: u64,
    base: ApplyPos,
    end: ApplyPos,
    /// It starts a generation (its first inner record is a store header).
    starts: bool,
    /// Its MAC, checked when the open checked the whole chain.
    mac: [u8; 16],
}

/// A stored archive read back beside its live store, every check of the open passed. It holds no
/// document bytes: each read loads what it needs from the host's store and drops it before it
/// answers, and first asks the live store's record 0 whether the archive is still the one opened.
#[derive(Clone)]
pub struct ArchiveRead {
    anchor: AnchorExt,
    line: Lineage,
    index: Vec<Entry>,
    segments: Vec<Segment>,
    /// The live store's length at the open (`snapshot_live_len`): a purge in
    /// progress (`0x09`) at or past it was started after the open (`MPCE-E1079`).
    snapshot_live_len: u64,
    /// What every read hides (`pending_purge_mask`): the targets of the purges in
    /// progress and of the purges nothing names yet, as the live records stood at the open
    /// ([`pending_mask`]). IDs only; empty with every purge finished.
    pending_purge_mask: Targets,
}

// no MACs, lineage or IDs: the anchor's counts, the index's length and whether reads mask
impl std::fmt::Debug for ArchiveRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArchiveRead")
            .field("records", &self.anchor.records)
            .field("segments", &self.segments.len())
            .field("end", &self.end())
            .field("masked", &!self.pending_purge_mask.is_empty())
            .finish()
    }
}

/// What a reader opened now hides (`HistoryArchive::read`): the targets of the purges the live
/// store holds that aren't finished, as its records say them, the same answer the document gives,
/// from its anchor's `purge_at`, its purges' change records and its `0x09` records
/// ([`pending_mask`]). A live record that can't be read could be one of them: `MPCE-E561`,
/// `MPCE-E563`. Asked of every archiving store, with an archive record or none: a replay of the
/// live store at an earlier position holds the content too.
fn mask_of(anchor: &AnchorExt, live: &dyn RecordSource) -> Result<Targets, ArchiveRefusal> {
    let bodies = (1..live.len()).map(|i| {
        let record = RecordIndex(i);
        let bytes = live
            .read_cow(record)
            .ok_or(Refusal::StoreCorrupt { record })?;
        body_of(&bytes).ok_or(Refusal::LoadCheck { record })
    });
    let through = ApplyPos::from_stored(anchor.purge_at);
    let mask = pending_mask(through, bodies).map_err(ArchiveRefusal::Read)?;
    Ok(mask)
}

/// `now` is a sound archive strictly newer than `then`: nothing lower, and more records or a later
/// purge.
fn newer(then: &AnchorExt, now: &AnchorExt) -> bool {
    now.purge_epoch >= then.purge_epoch
        && now.records >= then.records
        && now.segments >= then.segments
        && now.end >= then.end
        && (now.records > then.records || now.purge_epoch > then.purge_epoch)
}

impl HistoryArchive {
    /// Read a stored archive back for its history: every check of [`HistoryArchive::open_store`]
    /// in its order, and the archive must be exactly what the live store names (the open comes
    /// first). Keeps no document bytes.
    ///
    /// Beside a purge that isn't finished it opens all the same, and hides what that purge erases,
    /// which both stores hold until the purge's switch: the targets of every purge in progress (its
    /// `0x09`) and of every purge the live store took that nothing names yet
    /// (`HistoryArchive::start_rewrite_after` names it), as the live records say at the open, the
    /// same targets the document hides. Every read of the reader erases their content from each
    /// record it replays or lists, archived or live, after the record's MAC is checked, so no
    /// position, named version or change it gives shows any of it; erased text reads as a purged
    /// one does. A purge started or finished, or a cut, after the open is `MPCE-E1079` at the next
    /// read: open the reader again. After the archive's own checks, the live records are read once:
    /// one that can't be read is `MPCE-E561` or `MPCE-E563`.
    pub fn read(
        config: &Config,
        live: &dyn RecordSource,
        store: &dyn ArchiveStore,
    ) -> Result<ArchiveRead, ArchiveError> {
        let j = exact(config, live, store)?;
        let pending_purge_mask = mask_of(&j.anchor, live)?;
        let line = lineage_of(&*live_header(live)?);
        let index: Vec<Entry> = j
            .pieces
            .iter()
            .zip(0u64..)
            .filter_map(|(p, at)| match &p.held {
                Held::Segment { base, end, header } => Some(Entry {
                    at,
                    base: *base,
                    end: *end,
                    starts: header.is_some(),
                    mac: p.mac,
                }),
                Held::PurgeSeal(_) => None,
            })
            .collect();
        let mut segments: Vec<Segment> = Vec::new();
        for e in &index {
            match segments.last_mut() {
                Some(s) if !e.starts => s.end = e.end,
                _ => segments.push(Segment {
                    generation: segments.len() as u64,
                    base: e.base,
                    end: e.end,
                }),
            }
        }
        Ok(ArchiveRead {
            anchor: j.anchor,
            line,
            index,
            segments,
            snapshot_live_len: live.len(),
            pending_purge_mask,
        })
    }
}

impl ArchiveRead {
    /// The archived generations, oldest first: their positions, no records.
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// The last archived position (0: none).
    pub fn end(&self) -> ApplyPos {
        self.segments.last().map_or(ApplyPos::ZERO, |s| s.end)
    }

    /// The named version for position `at` as things stood at the open (the generation that
    /// holds it).
    pub fn name(&self, at: ApplyPos) -> NamedVersion {
        let generation = self
            .segments
            .iter()
            .find(|s| s.base < at && at <= s.end)
            .map_or(self.segments.len() as u64, |s| s.generation);
        NamedVersion { generation, at }
    }

    /// `records`, one generation's in order from its record 0 (an archived generation, or the live
    /// store), without the content of the targets of `pending_purge_mask`: each record that held
    /// some erased and sealed again for its place by the archive purge's rewriter, in memory only.
    /// A record to erase must carry its own MAC as stored first (`MPCE-E575`): the live store's
    /// records come in unchecked. Nothing changes with an empty mask.
    fn mask(&self, config: &Config, records: &mut [Vec<u8>]) -> Result<(), ArchiveError> {
        if self.pending_purge_mask.is_empty() {
            return Ok(());
        }
        let key = mac_key(config)?;
        let rewriter = Rewriter::new(&key, &self.line, &config.limits, &self.pending_purge_mask);
        rewriter.generation(records).map_err(ArchiveRefusal::Read)?;
        Ok(())
    }

    /// The live store's records as a read replays or lists them: masked ([`ArchiveRead::mask`]).
    fn live_records(
        &self,
        config: &Config,
        live: &dyn RecordSource,
    ) -> Result<Vec<Vec<u8>>, ArchiveError> {
        let mut records = (0..live.len())
            .map(|i| live.read(RecordIndex(i)).ok_or(ArchiveRefusal::Unknown))
            .collect::<Result<Vec<_>, _>>()?;
        self.mask(config, &mut records)?;
        Ok(records)
    }

    /// The archive records of generation `g`.
    fn span(&self, g: usize) -> Range<usize> {
        let n = self.index.len();
        let mut starts = (0..n).filter(|&i| i == 0 || self.index[i].starts);
        let first = starts.nth(g).unwrap_or(n);
        first..starts.next().unwrap_or(n)
    }

    /// Whether the archive is still the one opened, asked of the live store's CURRENT record 0
    /// before any content is read. Its own faults first (`MPCE-E560`,
    /// `MPCE-E563`). The same anchor and lineage: the records are checked one by one as a read
    /// loads them, unless a purge (its change record, or its `0x09`) was
    /// appended to the live store at or past its length at the open: `MPCE-E1079`, nothing read.
    /// Another anchor: the archive judged against it in the open's order, a fault with
    /// its own code; then another lineage is `MPCE-E1043`, a strictly newer state
    /// `MPCE-E1079`, an older one `MPCE-E1044`, and anything else `MPCE-E1046`.
    fn check(
        &self,
        config: &Config,
        live: &dyn RecordSource,
        store: &dyn ArchiveStore,
    ) -> Result<(), ArchiveError> {
        let header = live_header(live)?;
        let now = live_anchor(&header)
            .map_err(ArchiveRefusal::Read)?
            .unwrap_or(NO_ANCHOR);
        let line = lineage_of(&header);
        if now == self.anchor && line == self.line {
            let started = (self.snapshot_live_len..live.len()).any(|i| {
                live.read(RecordIndex(i))
                    .is_some_and(|b| starts_purge(&b, &config.limits))
            });
            if started {
                return Err(ArchiveRefusal::Moved.into());
            }
            if store.len() < self.anchor.records {
                return Err(fault(config, live, store));
            }
            return Ok(());
        }
        exact(config, live, store)?;
        Err(ArchiveError::Refused(if line != self.line {
            ArchiveRefusal::OtherStore
        } else if newer(&self.anchor, &now) {
            ArchiveRefusal::Moved
        } else if newer(&now, &self.anchor) {
            ArchiveRefusal::Behind
        } else {
            ArchiveRefusal::SegmentMac
        }))
    }

    /// Generation `g`'s records in `pieces`, each read from the store, its MAC checked for its
    /// index and equal to the one the open saw; any other record is the open's own answer for the
    /// archive as it now is, or `MPCE-E1046`. Then masked ([`ArchiveRead::mask`]): `pieces` start
    /// at the generation's first. Nothing decoded is kept on a refusal.
    fn load(
        &self,
        config: &Config,
        live: &dyn RecordSource,
        store: &dyn ArchiveStore,
        g: usize,
        pieces: Range<usize>,
    ) -> Result<Generation, ArchiveError> {
        let key = mac_key(config)?;
        let mut records = Vec::new();
        for i in pieces {
            let e = &self.index[i];
            let bytes = store.read_segment(ArchiveIndex(e.at))?;
            let read = bytes
                .as_deref()
                .and_then(|b| verified(&key, &self.line, &config.limits, e.at, b));
            match read {
                Some((ArchiveBody::Segment(body), mac)) if same(&mac, &e.mac) => {
                    records.extend(body.records);
                }
                _ => return Err(fault(config, live, store)),
            }
        }
        self.mask(config, &mut records)?;
        let s = &self.segments[g];
        Ok(Generation::new(s.base, records))
    }

    /// [`ArchiveRead::replay_to`] once the anchor is checked.
    fn replay(
        &self,
        schema: &Schema,
        config: &Config,
        live: &dyn RecordSource,
        store: &dyn ArchiveStore,
        at: ApplyPos,
    ) -> Result<Doc, ArchiveError> {
        let held: Generation;
        let live_records: Vec<Vec<u8>>;
        let records: &[Vec<u8>] = match self
            .segments
            .iter()
            .position(|s| s.base < at && at <= s.end)
        {
            Some(g) => {
                held = self.load(config, live, store, g, self.span(g))?;
                held.records()
            }
            None if at > self.end() => {
                live_records = self.live_records(config, live)?;
                &live_records
            }
            // at == 0: the first generation's record 0, from its first piece alone
            None => match self.segments.first() {
                Some(_) => {
                    let first = self.span(0).start;
                    held = self.load(config, live, store, 0, first..first + 1)?;
                    &held.records()[..1.min(held.records().len())]
                }
                None => {
                    live_records = live.read(RecordIndex(0)).into_iter().collect();
                    &live_records
                }
            },
        };
        let held_records = HeldRecords(records);
        let upto = if at == ApplyPos::ZERO || at == base_of(&held_records) {
            // the generation's own start: record 0, and its checkpoint's records
            records
                .iter()
                .take_while(|r| !matches!(kind_of(r), Some(Kind::Log(_))))
                .count()
        } else {
            record_taking(&held_records, at).ok_or(ArchiveRefusal::Unknown)? + 1
        };
        let (doc, _) = Doc::load(
            schema.clone(),
            config.clone(),
            &HeldRecords(&records[..upto]),
        )
        .map_err(ArchiveRefusal::Load)?;
        Ok(doc)
    }

    /// The document at position `at` (0: the empty document), loaded from the generation that
    /// holds it, or from `live` above the archive's end. The archive's moved since the open is
    /// `MPCE-E1079`, before anything is read.
    pub fn replay_to(
        &self,
        schema: &Schema,
        config: &Config,
        live: &dyn RecordSource,
        store: &dyn ArchiveStore,
        at: ApplyPos,
    ) -> Result<Doc, ArchiveError> {
        self.check(config, live, store)?;
        self.replay(schema, config, live, store, at)
    }

    /// The document at a named version: its generation must be the one that holds its position.
    pub fn replay_named(
        &self,
        schema: &Schema,
        config: &Config,
        live: &dyn RecordSource,
        store: &dyn ArchiveStore,
        v: NamedVersion,
    ) -> Result<Doc, ArchiveError> {
        self.check(config, live, store)?;
        if v.at != ApplyPos::ZERO && self.name(v.at).generation != v.generation {
            return Err(ArchiveRefusal::Behind.into());
        }
        self.replay(schema, config, live, store, v.at)
    }

    /// Every change after `since`, in apply order: the archived generations', each loaded alone
    /// and dropped before the next, then the live store's; each record masked as a replay's is.
    pub fn changes_since(
        &self,
        schema: &Schema,
        config: &Config,
        live: &dyn RecordSource,
        store: &dyn ArchiveStore,
        since: ApplyPos,
    ) -> Result<Vec<ChangeShape>, ArchiveError> {
        self.check(config, live, store)?;
        let mut out = Vec::new();
        for (g, s) in self.segments.iter().enumerate() {
            if s.end <= since {
                continue;
            }
            let gen = self.load(config, live, store, g, self.span(g))?;
            let held = HeldRecords(gen.records());
            let (doc, _) =
                Doc::load(schema.clone(), config.clone(), &held).map_err(ArchiveRefusal::Load)?;
            out.extend(
                doc.changes_since(since.max(gen.base), usize::MAX, &held)
                    .map_err(ArchiveRefusal::Read)?,
            );
        }
        // the live store as stored, or a masked copy of it while a purge isn't finished
        let masked: Vec<Vec<u8>>;
        let held: HeldRecords<'_>;
        let live: &dyn RecordSource = if self.pending_purge_mask.is_empty() {
            live
        } else {
            masked = self.live_records(config, live)?;
            held = HeldRecords(&masked);
            &held
        };
        let (doc, _) =
            Doc::load(schema.clone(), config.clone(), live).map_err(ArchiveRefusal::Load)?;
        out.extend(
            doc.changes_since(since.max(base_of(live)), usize::MAX, live)
                .map_err(ArchiveRefusal::Read)?,
        );
        Ok(out)
    }
}

/// A record that isn't the one the open saw: the open's own answer for the archive as it is now,
/// else `MPCE-E1046`.
fn fault(config: &Config, live: &dyn RecordSource, store: &dyn ArchiveStore) -> ArchiveError {
    match exact(config, live, store) {
        Err(e) => e,
        Ok(_) => ArchiveRefusal::SegmentMac.into(),
    }
}
