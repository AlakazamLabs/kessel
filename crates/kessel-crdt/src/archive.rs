//! The history archive (feature `unstable-history-archive`). Unstable and not covered by any
//! compatibility promise.
//!
//! A cut keeps the live store small and drops the records at or below its position. The archive
//! keeps them **verbatim** (record 0, its checkpoint if any, and every record up to the cut),
//! sealed in store records of kind `0x08`. Every prefix of a valid store is valid, so a
//! [`Segment`](crate::archive::Segment) is a store its generation once was: a replay loads it
//! through the one door, under the seals its generation wrote.
//!
//! - **Writer:** the cut itself. On a store that keeps an archive, `Cut::archive_segment` holds
//!   the dropped records sealed for their places ([`SealedCut`](crate::archive::SealedCut)), and
//!   the cut's own record 0 names them. The host makes them durable BEFORE it switches
//!   generations.
//! - **Open:** [`HistoryArchive::open_store`](crate::archive::HistoryArchive::open_store) holds
//!   the stored archive against what the live store's record 0 names, and takes back only what
//!   one unfinished cut left.
//! - **Reader:** [`HistoryArchive::read`](crate::archive::HistoryArchive::read), then
//!   [`ArchiveRead::replay_to`](crate::archive::ArchiveRead::replay_to) for the document at any
//!   kept position and [`ArchiveRead::changes_since`](crate::archive::ArchiveRead::changes_since)
//!   for the changes in order, the archive's and then the live store's.
//!   Beside a purge that isn't finished a reader opens and hides what the purge erases.
//! - **Named versions:** [`NamedVersion`](crate::archive::NamedVersion), a
//!   `(generation, position)` pointer of 16 bytes.
//!
//! Every call takes the host's [`Config`]: the records are sealed under the store's MAC key, so
//! with no store secret it is `MPCE-E566`. The host keeps the records behind
//! [`ArchiveStore`](crate::archive::ArchiveStore).
//!
//! Set aside by the path digest: `Store.cut_anchor`, the host-storage anchor of the cut
//! being made, which the cut writes into its record 0. Host storage, not document state.

use crate::api::{Config, Engine, History};
use crate::codec::format::{RecordIndex, StoreHeader};
use crate::codec::{Door, RecordBody};
use crate::engine::Doc;
use crate::erase::LoadFailure;
use crate::graph::digest::MacKey;
use crate::history::{ChangeShape, RecordSource};
use crate::refusal::Refusal;
use crate::schema::Schema;
use crate::{ApplyPos, Untrusted, DEFAULT_LIMITS};

#[path = "archive_store.rs"]
mod host;
pub use host::{ArchiveEntryMeta, ArchiveIndex, ArchiveStore, ArchiveStoreError};
/// The purge's rewrite of archived segments.
#[path = "archive_purge.rs"]
mod purge;
/// Step (b) of an archiving purge, the archive's half: the scan and its seal.
#[path = "archive_purge_job.rs"]
mod purge_job;
#[path = "archive_purge_seam.rs"]
pub(crate) mod purge_seam;
#[path = "archive_read.rs"]
mod read;
#[path = "archive_sealed.rs"]
mod sealed;
pub use purge_job::{ArchivePurgeJob, ArchivePurgeStaging, ArchiveRecordOutcome};
pub use read::ArchiveRead;
pub(crate) use sealed::{
    based_at_end, live_anchor, may_follow, naming, seal_dropped, without_anchor,
};
pub use sealed::{ArchiveError, PlacedCut, SealedCut};

/// Step (a) of an archiving purge: a purge in progress, and what its start
/// returns.
pub use crate::engine::archive_start::{PendingPurge, StartedPurge};

/// Steps (b) and (c) of an archiving purge, the live half: the purged
/// generation as built, as read back, its catch-up rounds and its install.
pub use crate::engine::archive_finish::{
    ArchivePurgeStaged, BuiltArchivePurge, EncodedArchivePurge, PurgeDeltaBatch,
};

/// Why the archive can't serve a read.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArchiveRefusal {
    /// A position below the live store's base, and the archive holds no segment
    /// (`MPCE-E1041 archive_missing`).
    Missing,
    /// The archive's bytes end inside a segment, and the tear isn't the crash shape (a torn tail
    /// behind exactly the anchor's segments, the live base at the anchor's end), or a read on an
    /// archive not opened since it was read back torn (`MPCE-E1042 archive_torn`).
    /// Nothing was truncated.
    Torn,
    /// The archive's last record past what the live store names is all there, and nothing in it
    /// can be read (`MPCE-E1042 archive_torn`): a crash leaves it on a file system that keeps a
    /// file's length and loses its bytes, and so could a damaged backup, so only the host can
    /// tell. [`HistoryArchive::drop_unreadable_tail`] is the way out. Nothing was changed.
    TornUnreadable,
    /// A segment's record 0 isn't this store lineage's: its key check, secret check or nonce
    /// differ (`MPCE-E1043 archive_other_store`).
    OtherStore,
    /// The segments don't chain to the live store: a base that isn't the previous end, or a
    /// last end that isn't the live checkpoint's position, or fewer segments than the live
    /// store's anchor names (`MPCE-E1044 archive_behind`).
    Behind,
    /// The archive holds segments past the live store's anchor that aren't the crash shape (two
    /// or more, or one that doesn't continue from the anchor's end): nothing was truncated
    /// (`MPCE-E1045 archive_ahead`).
    Ahead,
    /// A record's MAC, or the chain over them, doesn't verify: the archive's records aren't the ones
    /// this store archived at those places, or the last chain value isn't the anchor's
    /// (`MPCE-E1046 archive_segment_mac`; the store's analogue is `MPCE-E575`).
    SegmentMac,
    /// A purge finished rewriting the archive and the live store didn't switch: the archive ends in
    /// the next purge's seal, and the live store still holds the purged content
    /// (`MPCE-E1070 archive_purge_incomplete`). The host renames its staged live store over the
    /// live store, as the switch does, and opens again; the archive is never cut back.
    PurgeIncomplete,
    /// The archive moved to a sound, strictly newer state after this [`ArchiveRead`] was opened
    /// (a cut, a merge, a branch or a purge), judged against the live store's current anchor:
    /// nothing is damaged and nothing was changed, and the reader answers this until it is opened
    /// again (`MPCE-E1079 archive_read_moved`).
    Moved,
    /// The position is above the live store's last change.
    Unknown,
    /// The segment's or store's records didn't load (their own refusal, through the one door).
    Load(LoadFailure),
    /// A history read on a loaded segment refused, or the host's [`Config`] has no store secret,
    /// so no MAC can be made or checked (`MPCE-E566`, [`Refusal::StoreSecretMissing`]).
    Read(Refusal),
}

impl ArchiveRefusal {
    /// Its code, one of the archive's
    /// constants in `refusal::codes`.
    pub fn code(&self) -> &'static str {
        use crate::refusal::codes;
        match self {
            ArchiveRefusal::Missing => codes::ARCHIVE_MISSING.0,
            ArchiveRefusal::Torn | ArchiveRefusal::TornUnreadable => codes::ARCHIVE_TORN.0,
            ArchiveRefusal::OtherStore => codes::ARCHIVE_OTHER_STORE.0,
            ArchiveRefusal::Behind => codes::ARCHIVE_BEHIND.0,
            ArchiveRefusal::Ahead => codes::ARCHIVE_AHEAD.0,
            ArchiveRefusal::SegmentMac => codes::ARCHIVE_SEGMENT_MAC.0,
            ArchiveRefusal::PurgeIncomplete => codes::ARCHIVE_PURGE_INCOMPLETE.0,
            ArchiveRefusal::Moved => codes::ARCHIVE_READ_MOVED.0,
            ArchiveRefusal::Unknown => "MPCE-E261",
            ArchiveRefusal::Load(f) => f.refusal.code().0,
            ArchiveRefusal::Read(r) => r.code().0,
        }
    }

    /// What a host can tell its user to do next: every archive refusal has one (the registry's texts).
    /// An
    /// exhaustive match, with no wildcard arm, so a new variant without a text doesn't build. One
    /// code, one text: E1041 is [`Refusal::ArchiveMissing`]'s, E261 is
    /// [`Refusal::UnknownChange`]'s, and a wrapped refusal answers with its own.
    pub fn next_step(&self) -> Option<&'static str> {
        match self {
            ArchiveRefusal::Missing => Refusal::ArchiveMissing.next_step(),
            ArchiveRefusal::Torn => Some("Nothing was truncated or read: the history archive's bytes end inside a segment, and not in the one shape a crash while archiving leaves (whole segments exactly as the store names them, then a partial one). Keep this copy aside and restore the archive from another copy."),
            ArchiveRefusal::TornUnreadable => Some("Nothing was changed: the archive's last record, past what the store names, can't be read. If neither this store nor its archive was restored from a backup, call HistoryArchive::drop_unreadable_tail, then open again: the live store still holds everything in that record. If either was restored, find the store and archive that were written together."),
            // E1043
            ArchiveRefusal::OtherStore => Some("Nothing was read: the history archive's header, or a segment's first record, names another store. Find this store's own archive."),
            // E1044
            ArchiveRefusal::Behind => Some("Nothing was read: the history archive lacks segments the store names, or they don't follow on from one another up to where the store starts. Restore the archive from a backup that holds them."),
            // E1045
            ArchiveRefusal::Ahead => Some("Nothing was truncated or read: the history archive holds segments past what the store names. Call HistoryArchive::open_store to sweep an unfinished cut's tail; if open_store still refuses with this same code, restore the archive from the copy written with this store, or keep both aside and report it."),
            // E1046
            ArchiveRefusal::SegmentMac => Some("Nothing was read past this segment: its seal doesn't verify against the segment before it or against what the store names, a security signal (it was changed, or swapped in from another copy). Keep the archive aside, report it, and restore it from another copy. Never repair over it automatically."),
            // E1070
            ArchiveRefusal::PurgeIncomplete => Some("Nothing was opened: a purge finished rewriting the history archive before the live store switched, so the live store still holds purged content. Rename the staged live store over the live store, as the switch does, then open again. If the staged live store is gone, keep both the archive and the live store aside and report it. Never truncate the archive."),
            ArchiveRefusal::Moved => Some("Nothing was changed: this document's history was updated after you opened it. Open the history again, then list the changes again before using a position from the old view."),
            ArchiveRefusal::Unknown => Refusal::UnknownChange.next_step(),
            ArchiveRefusal::Load(f) => f.refusal.next_step(),
            ArchiveRefusal::Read(r) => r.next_step(),
        }
    }
}

/// One archived generation as a reader knows it: the positions it spans, and no record bytes (a
/// read loads them from the host's store, one generation at a time).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    /// The generation these records were (0: the store as created).
    pub generation: u64,
    /// The position the generation started from (its checkpoint's, or 0).
    pub base: ApplyPos,
    /// The cut's position: the last change the segment holds.
    pub end: ApplyPos,
}

/// One archived generation's records, loaded for one read and dropped before it answers.
pub(crate) struct Generation {
    pub(crate) base: ApplyPos,
    records: Vec<Vec<u8>>,
}

impl Generation {
    fn new(base: ApplyPos, records: Vec<Vec<u8>>) -> Generation {
        Generation { base, records }
    }

    /// Its records, as the old generation stored them.
    pub(crate) fn records(&self) -> &[Vec<u8>] {
        &self.records
    }
}

/// The anchor chain's start value: what the first record's step
/// chains, and an empty archive's anchor MAC. A value fed to the MAC, not a label.
pub(crate) const ARCHIVE_CHAIN_START: [u8; 16] = [0; 16];

/// The store's MAC key under the host's config (`MPCE-E566` with no store secret).
pub(crate) fn mac_key(config: &Config) -> Result<MacKey, ArchiveRefusal> {
    crate::store::archive_mac_key(&config.digest_key, config.store_secret.as_ref())
        .ok_or(ArchiveRefusal::Read(Refusal::StoreSecretMissing))
}

/// Whether two MACs are equal (constant time over their 16 bytes).
fn same(a: &[u8; 16], b: &[u8; 16]) -> bool {
    a.iter().zip(b.iter()).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

/// What [`HistoryArchive::open_store`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opened {
    /// The archive is exactly what the anchor names.
    Exact,
    /// The crash shape: one whole segment past the anchor (a cut archived but never switched),
    /// truncated back to the anchor. The next cut archives the same records again. For a stored
    /// archive, every whole piece of that one cut, and a torn piece after them.
    TruncatedOne,
    /// The second crash shape: a crash during the segment's append, so a torn tail behind exactly
    /// the anchor's segments. The torn bytes alone are truncated; they were never anchored, and the
    /// live store still holds their records, so the next cut archives them again.
    TruncatedTorn,
}

/// A named version: a pointer into the archive or the live store. 16 bytes, two u64 LE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NamedVersion {
    /// The generation that held the position when it was named (a hint the reader checks).
    pub generation: u64,
    /// The change's permanent apply position.
    pub at: ApplyPos,
}

impl NamedVersion {
    /// Its 16 bytes.
    pub fn to_bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&self.generation.to_le_bytes());
        b[8..].copy_from_slice(&self.at.get().to_le_bytes());
        b
    }

    /// From its 16 bytes.
    pub fn from_bytes(b: [u8; 16]) -> NamedVersion {
        let mut g = [0u8; 8];
        let mut a = [0u8; 8];
        g.copy_from_slice(&b[..8]);
        a.copy_from_slice(&b[8..]);
        NamedVersion {
            generation: u64::from_le_bytes(g),
            at: ApplyPos::from_stored(u64::from_le_bytes(a)),
        }
    }
}

/// Records held in memory, as a [`RecordSource`]: a segment's prefix for a replay.
pub struct HeldRecords<'a>(pub &'a [Vec<u8>]);

impl RecordSource for HeldRecords<'_> {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn byte_len(&self) -> u64 {
        self.0.iter().map(|e| e.len() as u64).sum()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn read(&self, at: RecordIndex) -> Option<Vec<u8>> {
        self.0.get(usize::try_from(at.0).ok()?).cloned()
    }

    fn read_cow(&self, at: RecordIndex) -> Option<std::borrow::Cow<'_, [u8]>> {
        self.0
            .get(usize::try_from(at.0).ok()?)
            .map(|r| std::borrow::Cow::Borrowed(r.as_slice()))
    }
}

/// What one record is, for the archive's reads: decoded through the one door.
pub(crate) enum Kind {
    Header(Box<StoreHeader>),
    Checkpoint(ApplyPos),
    Log(ApplyPos),
    Other,
}

/// The first record in `bytes`, decoded through the one door.
pub(crate) fn body_of(bytes: &[u8]) -> Option<RecordBody> {
    // the store it comes from may hold longer records than the default limits allow
    let limits = DEFAULT_LIMITS
        .with_record_bytes(DEFAULT_LIMITS.record_bytes.max(bytes.len()))
        .with_string_bytes_per_op(DEFAULT_LIMITS.string_bytes_per_op.max(bytes.len()));
    let recs = crate::codec::Codec::decode_records(Untrusted(bytes), &limits)
        .ok()?
        .into_vec();
    recs.into_iter().next().map(|rec| rec.body)
}

pub(crate) fn kind_of(bytes: &[u8]) -> Option<Kind> {
    Some(match body_of(bytes)? {
        RecordBody::Header(h) => Kind::Header(Box::new(h)),
        RecordBody::Checkpoint(c) => Kind::Checkpoint(c.at),
        RecordBody::StructuredCheckpoint(c) => Kind::Checkpoint(c.text.at),
        RecordBody::Log { at, .. } | RecordBody::StampedLog { at, .. } => Kind::Log(at),
        _ => Kind::Other,
    })
}

/// Whether `bytes` is a record that starts a purge on a store that keeps an archive: a purge in
/// progress (`0x09`), or a purge's change record, which another device's purge writes first.
pub(crate) fn starts_purge(bytes: &[u8], limits: &crate::Limits) -> bool {
    crate::codec::Codec::decode_records(Untrusted(bytes), limits)
        .ok()
        .and_then(|recs| recs.into_vec().into_iter().next())
        .is_some_and(|rec| match rec.body {
            RecordBody::PurgePending(_) => true,
            RecordBody::StampedLog { body, .. } => body.runs.iter().any(|r| {
                let mut segments = r.segments.iter();
                segments.any(|s| matches!(s, crate::codec::Segment::TextPurge(_)))
            }),
            _ => false,
        })
}

/// A store lineage: its key check, secret check and nonce.
type Lineage = ([u8; 32], [u8; 32], [u8; 16]);

/// The position a store's records start from: its checkpoint's, or 0.
fn base_of(records: &dyn RecordSource) -> ApplyPos {
    if records.len() < 2 {
        return ApplyPos::ZERO;
    }
    match records.read(RecordIndex(1)).as_deref().and_then(kind_of) {
        Some(Kind::Checkpoint(at)) => at,
        _ => ApplyPos::ZERO,
    }
}

/// The index of the record that takes position `at`, in `records` (None: none does).
fn record_taking(records: &dyn RecordSource, at: ApplyPos) -> Option<usize> {
    (1..records.len()).find_map(|i| {
        match records.read(RecordIndex(i)).as_deref().and_then(kind_of) {
            Some(Kind::Log(p)) if p == at => usize::try_from(i).ok(),
            _ => None,
        }
    })
}

/// The history archive's calls: open, read and repair a stored archive beside its live store.
/// It holds nothing; [`ArchiveRead`] is what a read keeps.
#[derive(Clone, Debug)]
pub struct HistoryArchive(());
