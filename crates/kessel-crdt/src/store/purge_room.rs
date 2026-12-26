//! THE ONE CHECK that a purge which has started can always finish: record 1 of a store that keeps
//! a history archive is written and archived only when the most bytes purges can ever make
//! of it, its ceiling (`crate::codec::engine_internal::ceiling`), is within `Limits::record_bytes`.
//! A purge never raises a ceiling, so the check holds from then on. Under a limit lowered since, the
//! document opens all the same, and a purge that needs more waits for the limit ([`within`],
//! `MPCE-E1089`).
//!
//! Every writer of such a record asks here, and this file alone calls the ceiling's code:
//! - a cut and the Swap, for their new record 1 and the checkpoint they archive ([`of_cut`], from
//!   `Doc::keep_archived`), then at the adoption and the stage ([`fits`], from
//!   `Store::adopt_cut_checks`: a comparison, no record read);
//! - `Engine::checkpoint` and `Engine::checkpoint_parts` ([`has_room`], from
//!   `Doc::checkpoint_records`), where what they write is the store's own record 1 and nowhere else
//!   (`Doc::needs_purge_room` decides, for every caller); and the cut a refused purge tries
//!   (`Doc::cut_record1`);
//! - record 1 of a store built from a checkpoint (`Store::take_checkpoint`): a fork at an earlier
//!   version, whose store keeps no archive, so it isn't asked today;
//! - `Engine::encode_records`, where it seals record 1 again ([`has_room`]);
//! - the purge's own rewrite ([`kept_by_purge`], from `Store::purged_generation`), where it can't
//!   refuse;
//! - the load ([`loaded`]), which measures record 1 and never refuses for its ceiling. A generation
//!   from another machine comes in by a load, or as updates;
//! - a purge, before it takes or stages anything ([`within`]: `HistoryArchive::start_purge` for the
//!   live record 1, `ArchivePurgeJob` for every record of both stores).
//!
//! The purge-room guard fails on another writer.
//!
//! What is taken after a record 1 was measured is summed for the meter alone ([`Grown`]), and
//! refuses nothing; nor does the meter mind a measured ceiling over the limit in force.
//!
//! **Cost:** one walk of the record: a plain text checkpoint's runs and texts are read in place,
//! one at a time; a checkpoint with structured sections is decoded once more. Only on a store that
//! keeps an archive, or starts one. The Swap does it off the document's lock, `Engine::cut` where
//! it writes the checkpoint, on the fork it cuts.

use crate::codec::engine_internal::ceiling::{self, Growing};
pub(crate) use crate::codec::engine_internal::ceiling::{RootCounts, Widest};
use crate::codec::engine_internal::ckpt_write::CkptFeed;
use crate::codec::format::{StoreHeader, FEATURE_REQUIRED_HISTORY_ARCHIVE};
use crate::codec::id::Epoch;
use crate::codec::{
    Checkpoint, DecodeRefusal, Limits, Record, RecordBody, ARCHIVE_SEGMENT_FRAME_OVERHEAD,
};
use crate::graph::metering::varint_bytes;
use crate::refusal::{CheckpointLimit, Refusal};
use crate::Canonical;

/// Whether `h`, a store's record 0, names a history archive (required bit 6).
pub(crate) fn asked(h: &StoreHeader) -> bool {
    h.required & FEATURE_REQUIRED_HISTORY_ARCHIVE != 0
}

/// The ceiling of `entry`, one record as stored or about to be.
pub(crate) fn ceiling_of(entry: &[u8], limits: &Limits) -> Result<u64, Refusal> {
    ceiling::of_entry(entry, limits).map_err(Refusal::Decode)
}

/// `MPCE-E1010` for a checkpoint that needs `bytes`, its room for purges counted.
fn over(bytes: u64, limits: &Limits) -> Refusal {
    Refusal::CheckpointOverLimit {
        cause: CheckpointLimit::RecordBytes {
            bytes,
            limit: limits.record_bytes as u64,
        },
    }
}

/// A checkpoint's ceiling, measured before, against the limit in force: `MPCE-E1010` over it.
pub(crate) fn fits(ceiling: Option<u64>, limits: &Limits) -> Result<(), Refusal> {
    match ceiling {
        Some(c) if c > limits.record_bytes as u64 => Err(over(c, limits)),
        _ => Ok(()),
    }
}

/// `record1`'s ceiling, or `MPCE-E1010` naming it when it is over `record_bytes`.
pub(crate) fn has_room(record1: &[u8], limits: &Limits) -> Result<u64, Refusal> {
    let c = ceiling_of(record1, limits)?;
    fits(Some(c), limits)?;
    Ok(c)
}

/// An archiving cut: its new `record1`, and `archived`, the ceiling of the checkpoint it archives
/// (`None`: it archives none). `MPCE-E1010` names the larger of the two, so a host that raises
/// the limit to it is not refused again for the other. `record1`'s own ceiling.
pub(crate) fn of_cut(
    record1: &[u8],
    archived: Option<u64>,
    limits: &Limits,
) -> Result<u64, Refusal> {
    let c = ceiling_of(record1, limits)?;
    let most = Some(c.max(archived.unwrap_or(0)));
    fits(most, limits)?;
    Ok(c)
}

/// What checkpoint `c`'s text roots hold and may come to hold, for [`sized`].
pub(crate) fn may_hold(c: &Checkpoint) -> Vec<Growing> {
    ceiling::roots_growing(c)
}

/// A writer's `MPCE-E1010` for `record_bytes` (its record over the limit as it is) with the room
/// for purges counted, on an archiving store: `parts` is [`may_hold`] of what it wrote (`None`: a
/// store that keeps none), and `epoch` the record's. Any other refusal as it was.
pub(crate) fn sized(
    e: Refusal,
    epoch: Epoch,
    parts: Option<Vec<Growing>>,
    limits: &Limits,
) -> Refusal {
    match (e, parts) {
        (
            Refusal::CheckpointOverLimit {
                cause: CheckpointLimit::RecordBytes { bytes, .. },
            },
            Some(parts),
        ) => over(ceiling::record_ceiling(bytes, epoch, parts), limits),
        (e, _) => e,
    }
}

/// [`sized`] for the streamed writer, its runs read from `feed` again (the refusal's road only).
pub(crate) fn sized_feed<F: CkptFeed<Error = Refusal>>(
    e: Refusal,
    epoch: Epoch,
    feed: &F,
    limits: &Limits,
) -> Refusal {
    match &e {
        Refusal::CheckpointOverLimit {
            cause: CheckpointLimit::RecordBytes { .. },
        } => match ceiling::feed_growing(feed) {
            Ok(parts) => sized(e, epoch, Some(parts), limits),
            Err(r) => r,
        },
        _ => e,
    }
}

/// `e`, an archiving cut's `MPCE-E1010` for `record_bytes`, naming `archived` when that is larger
/// ([`of_cut`]'s rule, where the new record 1 was refused by its writer).
pub(crate) fn at_least(e: Refusal, archived: Option<u64>, limits: &Limits) -> Refusal {
    match e {
        Refusal::CheckpointOverLimit {
            cause: CheckpointLimit::RecordBytes { bytes, .. },
        } => over(bytes.max(archived.unwrap_or(0)), limits),
        e => e,
    }
}

/// Record 1 of an archiving store as a load reads it, its MAC verified: its ceiling, measured for
/// [`within`], which Step (a) and the job ask. A load never refuses for it: a document opens under
/// any limit its records themselves are within, and only a purge that needs more says so
/// (`MPCE-E1089`).
pub(crate) fn loaded(entry: &[u8], limits: &Limits) -> Result<u64, Refusal> {
    ceiling_of(entry, limits)
}

/// Checkpoint `rec`, erased by a purge and sealed as `sealed`: it is written, and its ceiling is
/// within the limit, since the one it was written with was and a purge raises none. An engine bug
/// otherwise, never a refusal of the purge for its size: under a lowered limit the job has refused
/// by the same ceiling before ([`within`], `MPCE-E1089`). Any other record is as it was sealed.
pub(crate) fn kept_by_purge(
    rec: &Record,
    sealed: Result<Canonical, Refusal>,
    limits: &Limits,
) -> Result<Canonical, Refusal> {
    if rec.body.checkpoint().is_none() {
        return sealed;
    }
    match sealed {
        Ok(s) if ceiling::after_purges(rec, s.as_bytes().len()) <= limits.record_bytes as u64 => {
            Ok(s)
        }
        Ok(_) | Err(Refusal::Decode(DecodeRefusal::FrameTooLarge)) => Err(NO_ROOM),
        Err(e) => Err(e),
    }
}

/// The most a purge may have to write: the longest record and the longest archive record, each at
/// its ceiling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Needs {
    /// The longest record of either store, against `record_bytes`.
    pub(crate) record: u64,
    /// The longest archive record, against `archive_record_bytes`.
    pub(crate) archive_record: u64,
}

/// THE place `MPCE-E1089` is made: `needs` within the limits in force, or the refusal, naming the
/// one size of `record_bytes` that is enough for all of them. `started`: the job asks, a purge in
/// progress; else Step (a), before anything is taken.
///
/// `Limits::with_record_bytes(needed)` keeps `archive_record_bytes` at that and
/// [`ARCHIVE_SEGMENT_FRAME_OVERHEAD`] or more, so the longest archive record fits too. The limits
/// are taken the same way here: an `archive_record_bytes` a host set below what its field asks
/// counts as the least it may be, so `needed` is always more than `record_bytes` in force.
pub(crate) fn within(needs: Needs, limits: &Limits, started: bool) -> Result<(), Refusal> {
    let limits = limits.with_record_bytes(limits.record_bytes);
    let value = limits.record_bytes as u64;
    if needs.record <= value && needs.archive_record <= limits.archive_record_bytes as u64 {
        return Ok(());
    }
    let alone = needs
        .archive_record
        .saturating_sub(ARCHIVE_SEGMENT_FRAME_OVERHEAD as u64);
    Err(Refusal::PurgeNeedsLimit {
        limit: "record_bytes",
        value,
        needed: needs.record.max(alone),
        started,
    })
}

const NO_ROOM: Refusal = Refusal::Invariant {
    name: "an archiving store's checkpoint has room for its purges",
};

/// What a store took since the ceiling of its record 1 was measured, as the most that can add to
/// the ceiling of the checkpoint a cut would write: sums that only rise, kept as each log record is
/// taken ([`Grown::took`]). An adopted cut keeps what was taken after it was made
/// ([`Grown::since`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Grown {
    /// The most the log records can add to its text part
    /// (`crate::codec::engine_internal::ceiling::change_adds`).
    bytes: u64,
    /// The same to its list and map roots' sections.
    sections: u64,
    /// The log records, and the records of purges in progress.
    records: u64,
    /// The S records.
    stable: u64,
    /// The events of the changes the measured checkpoint lists: at least its characters that
    /// aren't settled, each of which takes a byte more once it is.
    listed: u64,
    /// Whether some of those changes were in S already: a later cut may compact them.
    waiting: bool,
    /// What a later epoch's number takes past the measured record's.
    epoch: u64,
    /// The part size the measured checkpoint was cut at (it says nothing where one record held it).
    part: u64,
}

/// A document's structured roots, for what they can add to record 1 ([`Grown::bound`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sections {
    /// The part size a cut would write at. With any section in it record 1 is no longer than this
    /// (`crate::codec::engine_internal::ckpt::cut_layout`), and with none the list of where its parts
    /// start is no longer either.
    pub(crate) part: u64,
    /// At least what the sections of the list and map roots take when they hold nothing, and the
    /// first parts named: added where the measured checkpoint may have had none of it.
    pub(crate) heads: u64,
    /// Whether the measured checkpoint took more than one record, so that sections may be left to
    /// its parts.
    pub(crate) in_parts: bool,
    /// Whether a tree root holds anything.
    pub(crate) trees: bool,
}

impl Sections {
    /// Of a document whose structured roots are named `names`, cut at `part`.
    pub(crate) fn named<'a>(names: impl Iterator<Item = &'a str>, part: u64) -> Sections {
        let (mut heads, mut longest) = (2u64, 0u64);
        for n in names {
            let n = n.len() as u64;
            // an empty section: its name, kind and version, two lengths, and at most its cut, five
            // counts and a flags byte (a tree's; the others have three counts)
            heads = heads
                .saturating_add(ceiling::prefixed(n))
                .saturating_add(12);
            longest = longest.max(n);
        }
        // Where the sections no longer fit in one record, record 1 lists where each part starts,
        // a name and an entry number each. Two parts in a row hold more than one part's bytes, so
        // past the first of them the list takes less than what left record 1 for the parts.
        let starts = longest.saturating_add(20).saturating_mul(3);
        Sections {
            part,
            heads: heads.saturating_add(starts),
            ..Sections::default()
        }
    }
}

impl Grown {
    /// Nothing since the checkpoint `measured`: `listed`, its changes' events and whether some were
    /// in S; a cut writes it at an epoch of `epoch` bytes more. `part`: the size it was cut at.
    pub(crate) fn at((listed, waiting): (u64, bool), epoch: u64, part: u64) -> Grown {
        Grown {
            listed,
            waiting,
            epoch,
            part,
            ..Grown::default()
        }
    }

    /// The part size it keeps, for a checkpoint's later records.
    pub(crate) fn part(&self) -> u64 {
        self.part
    }

    /// One record taken, `w` the document's widest numbers with it.
    pub(crate) fn took(&mut self, body: &RecordBody, w: &Widest) {
        match body {
            RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. } => {
                self.records = self.records.saturating_add(1);
                let adds = ceiling::change_adds(body, w);
                self.bytes = self.bytes.saturating_add(adds.text);
                self.sections = self.sections.saturating_add(adds.sections);
            }
            RecordBody::PurgePending(_) => self.records = self.records.saturating_add(1),
            RecordBody::Stable { .. } => self.stable = self.stable.saturating_add(1),
            _ => {}
        }
    }

    /// These sums as a cut at the part size `part` keeps them, `listed` its checkpoint's
    /// ([`Grown::at`]).
    pub(crate) fn cut(&self, (listed, waiting): (u64, bool), part: u64) -> Grown {
        Grown {
            listed,
            waiting,
            part,
            ..*self
        }
    }

    /// What was taken after the cut that kept `then`, of its checkpoint.
    pub(crate) fn since(&self, then: &Grown) -> Grown {
        Grown {
            bytes: self.bytes.saturating_sub(then.bytes),
            sections: self.sections.saturating_sub(then.sections),
            records: self.records.saturating_sub(then.records),
            stable: self.stable.saturating_sub(then.stable),
            listed: then.listed,
            waiting: then.waiting,
            epoch: 0,
            part: then.part,
        }
    }

    /// The most the structured roots' sections can add to record 1 (each of them holds: the smaller
    /// is right too).
    /// - Every section in record 1: the rows the ops since wrote and an empty section's bytes for
    ///   each root, by the encoder's own sizes.
    /// - Whatever is in it: one part, since the writer puts a section in record 1 only while the
    ///   whole record is no longer than that. This one alone where the rows since don't say it all:
    ///   the measured checkpoint left sections to its parts, which a later record 1 may hold; or a
    ///   tree root, whose rows S moving and a second writer change too.
    fn sections(&self, s: &Sections) -> u64 {
        if s.in_parts || s.trees {
            return s.part;
        }
        match self.sections {
            0 => 0,
            n => n.saturating_add(s.heads).min(s.part),
        }
    }

    /// At least the ceiling of the checkpoint a cut would write now, `measured` the ceiling at the
    /// last cut or load. A load may measure one over the limit in force: it is reported as any
    /// other. That number itself when nothing was taken since that can raise it. `w` the
    /// document's widest numbers, `prefix` the most a compacted prefix takes, `roots` its roots,
    /// `s` its structured ones. O(1).
    pub(crate) fn bound(
        &self,
        measured: u64,
        w: &Widest,
        prefix: u64,
        roots: u64,
        s: &Sections,
    ) -> u64 {
        let measured = measured.saturating_add(self.epoch);
        // a checkpoint whose changes had all settled has none left to settle
        let settles = self.listed > 0 && (self.stable > 0 || self.waiting);
        // its sections, placed anew: in parts of another size, or a tree's once S moved
        let placed = (s.in_parts && self.part != s.part) || (s.trees && self.stable > 0);
        if self.records == 0 && !settles && !placed {
            return measured;
        }
        let settling = if settles { self.listed } else { 0 };
        // an agent whose changes settled: its whole prefix, a floor's IDs, and the run S parts
        let agent = prefix
            .saturating_add(w.id.saturating_mul(6))
            .saturating_add(16);
        let more = [settling, w.agents.saturating_mul(agent), self.sections(s)];
        let more = more.into_iter().fold(self.bytes, u64::saturating_add);
        // the counts, and the lengths of the record, its sections and its roots': a number that
        // grows by `n` takes at most `n`'s own bytes more
        let numbers = roots.saturating_mul(8).saturating_add(16);
        let number = varint_bytes(more.saturating_add(numbers.saturating_mul(10)));
        measured
            .saturating_add(more)
            .saturating_add(numbers.saturating_mul(number))
    }
}

/// `n` bytes with the length they are written behind, as an archived piece holds each record.
pub(crate) fn behind_length(n: u64) -> u64 {
    ceiling::prefixed(n)
}

/// At least a text root's ceiling, from its counters alone ([`RootCounts`]): `Doc::checkpoint_bound`.
pub(crate) fn root_at_most(c: &RootCounts) -> u64 {
    ceiling::RootSums::at_most(c).growing().most
}
