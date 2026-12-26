//! The history archive in its stored form: one cut's dropped records as sealed `0x08` records, the
//! open that holds them against the live store's anchor, and the reads back.
//!
//! The anchor is in the live store's own record 0 (header extension tag 2, beside required bit 6).
//! An archiving store's cut seals the pieces and writes the anchor; the host stores the pieces
//! first, and they count only once the new generation is switched in.

use super::{
    base_of, kind_of, mac_key, same, ApplyPos, ArchiveIndex, ArchiveRefusal, ArchiveStore,
    ArchiveStoreError, HistoryArchive, Kind, Lineage, Opened, ARCHIVE_CHAIN_START,
};
use crate::api::Config;
use crate::codec::format::{
    HeaderExt, RecordIndex, StoreHeader, FEATURE_REQUIRED_HISTORY_ARCHIVE,
    HEADER_EXT_ARCHIVE_ANCHOR,
};
use crate::codec::id::Epoch;
use crate::codec::{
    torn_archive, AnchorExt, AnchorExtRefusal, ArchiveBody, ArchiveRecord, PurgeSealBody, Record,
    SegmentBody, TornArchive, ARCHIVE_SEGMENT_FRAME_OVERHEAD, MAX_ARCHIVE_SEGMENT_RECORDS,
};
use crate::codec::{Door, RecordBody};
use crate::engine::Doc;
use crate::graph::digest::{archive_chain_next, archive_record_mac, MacKey};
use crate::history::{CutCancel, RecordSource};
use crate::refusal::Refusal;
use crate::store::purge_room::{behind_length, ceiling_of};
use crate::{Canonical, Limits, Untrusted};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// The record bytes a shipped build closes a piece at.
const SHIPPED_PIECE_BYTES: usize = 1 << 20;
/// The record bytes a piece is closed at (tests: small, so a small cut has several pieces). A
/// bigger record goes alone in its own piece.
const PIECE_BYTES: usize = SHIPPED_PIECE_BYTES;

/// The record bytes a piece is closed at.
fn piece_bytes() -> usize {
    PIECE_BYTES
}

/// A record's MAC and the checksum after it: the bytes its MAC doesn't cover.
const MAC_AND_CRC: usize = 16 + 4;

/// Why a call on an [`ArchiveStore`] stopped: the archive's refusal, or the host's own failure.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArchiveError {
    /// The archive refused; nothing was written.
    Refused(ArchiveRefusal),
    /// The host's store failed.
    Store(ArchiveStoreError),
}

impl From<ArchiveRefusal> for ArchiveError {
    fn from(r: ArchiveRefusal) -> Self {
        Self::Refused(r)
    }
}

impl From<ArchiveStoreError> for ArchiveError {
    fn from(e: ArchiveStoreError) -> Self {
        Self::Store(e)
    }
}

/// One cut's dropped records, sealed for their places in the archive.
#[derive(Clone, PartialEq, Eq)]
pub struct SealedCut {
    first: ArchiveIndex,
    /// The store these pieces are sealed for.
    line: Lineage,
    pieces: Vec<Canonical>,
    /// Each piece's own MAC, by piece: what the archive must end with before the next piece.
    macs: Vec<[u8; 16]>,
    anchor: AnchorExt,
    /// The ceiling of the checkpoint these pieces hold, its size with the room its purges may need
    /// (`None`: no checkpoint).
    checkpoint: Option<u64>,
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for SealedCut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SealedCut")
            .field("first", &self.first)
            .field("pieces", &self.pieces.len())
            .field("anchor", &self.anchor)
            .finish()
    }
}

/// Tests only, never shipped: [`SealedCut::place`] skips
/// its purge-in-progress check (its check 2).
const PLACE_IGNORES_PENDING: bool = false;
/// Tests only, never shipped: [`SealedCut::place`] skips its
/// `purge_epoch` check (its check 3).
const PLACE_IGNORES_EPOCH: bool = false;
/// Tests only, never shipped:
/// [`PlacedCut::append_piece`] skips its purge-start check (its check (i)).
const APPEND_IGNORES_GEN: bool = false;

/// The archive's refusal for the engine's refusal `r`.
pub(super) fn refused(r: Refusal) -> ArchiveError {
    ArchiveError::Refused(ArchiveRefusal::Read(r))
}

impl SealedCut {
    /// The index its first piece is sealed for.
    pub fn first(&self) -> ArchiveIndex {
        self.first
    }

    /// The ceiling of the checkpoint this cut archives (`store::purge_room`): it stays within
    /// `Limits::record_bytes`, so a purge of the archive can always write it again.
    pub(crate) fn checkpoint_ceiling(&self) -> Option<u64> {
        self.checkpoint
    }

    /// What the new live generation's record 0 names once every piece is durable.
    pub fn anchor(&self) -> AnchorExt {
        self.anchor
    }

    /// The archive is the one this cut was sealed after, and `doc` is the document it was cut
    /// from with no archive purge begun since: the only way to its pieces. It reads the store
    /// and writes nothing. Its checks, in order:
    /// 1. `doc`'s store is the one the cut was sealed for (`MPCE-E188`);
    /// 2. every purge applied to `doc` is named by a purge in progress (`MPCE-E568`: call
    ///    `HistoryArchive::start_rewrite_after`), and none is in progress (`MPCE-E1081`; after a crash
    ///    too, once `Doc::load` restored it);
    /// 3. the cut was sealed under the archive purge `doc`'s live record 0 names (its
    ///    `purge_epoch`; `MPCE-E1081`): a cut taken before a purge is refused after its switch too;
    /// 4. the archive ends exactly where this cut was sealed, so another writer's records and a
    ///    crashed cut's are refused ([`ArchiveStoreError::IndexMismatch`]; an open takes the
    ///    second kind back first); and its last record is this store's, sealed for that place, or
    ///    it's `MPCE-E1043` for another store's archive and `MPCE-E1046` for a damaged one.
    ///
    /// A cut taken before an archive purge began must not be appended: it holds what the purge
    /// erases. `place` refuses it while the purge is in progress and after it, and
    /// [`PlacedCut::append_piece`] refuses every piece of a cut placed before a purge began on
    /// `doc` or on a copy of it: a twin, or a fork at its version, attached or detached with
    /// `Engine::into_independent` (`MPCE-E1081`). Discard it and take a fresh cut; one refused for
    /// a purge on a detached copy alone costs the host one more cut, never a wrong archive.
    ///
    /// A host that writes the pieces in several small transactions before the switch places the
    /// cut once, before the first piece, and needs no `&Doc` after it; the switch's transaction
    /// then checks only that the archive holds the anchor's count of records plus the pieces. That
    /// is enough while no other write reaches the archive in between, which the [`ArchiveStore`]
    /// contract requires (one archive writer at a time).
    pub fn place(
        &self,
        doc: &Doc,
        store: &dyn ArchiveStore,
    ) -> Result<PlacedCut<'_>, ArchiveError> {
        // read first: a purge started after this read, here or on a copy, refuses every piece
        let purge_gen = Arc::clone(doc.purge_gen());
        let captured_purge_gen = purge_gen.load(Ordering::Acquire);
        let (header, config) = doc.archive_place_parts();
        if lineage_of(header) != self.line {
            return Err(refused(Refusal::WrongReplica));
        }
        doc.unnamed_purge_held().map_err(refused)?;
        if doc.has_pending_purge() && !PLACE_IGNORES_PENDING {
            return Err(refused(Refusal::ArchivePurgeInProgress));
        }
        if self.anchor.purge_epoch != doc.archive_purge_epoch() && !PLACE_IGNORES_EPOCH {
            return Err(refused(Refusal::ArchivePurgeInProgress));
        }
        let (key, prev_mac) = self.placed_after(config, store)?;
        Ok(PlacedCut {
            cut: self,
            key,
            limits: config.limits,
            purge_gen,
            captured_purge_gen,
            prev_mac,
        })
    }

    /// [`SealedCut::place`]'s check 4 under `config`: the store's MAC key and the MAC of the
    /// archive's last record (none for an empty archive).
    fn placed_after(
        &self,
        config: &Config,
        store: &dyn ArchiveStore,
    ) -> Result<(MacKey, Option<[u8; 16]>), ArchiveError> {
        let at = ArchiveIndex(store.len());
        if at != self.first {
            return Err(ArchiveStoreError::index_mismatch(at, self.first).into());
        }
        let key = mac_key(config)?;
        let Some(last) = at.0.checked_sub(1) else {
            return Ok((key, None));
        };
        match verified(
            &key,
            &self.line,
            &config.limits,
            last,
            &bytes_at(store, last)?,
        ) {
            Some((_, mac)) => Ok((key, Some(mac))),
            None => Err(mac_failure(store, &self.line, &config.limits)),
        }
    }

    /// Place the cut ([`SealedCut::place`]), then append every piece in order
    /// ([`PlacedCut::append_piece`]). On a refusal of the place nothing was written; a piece
    /// refused after it (a purge begun meanwhile on a copy) leaves the pieces before it, the
    /// unfinished cut's tail an open takes back.
    pub fn append_to(&self, doc: &Doc, store: &mut dyn ArchiveStore) -> Result<(), ArchiveError> {
        let placed = self.place(doc, store)?;
        for k in 0..placed.len() {
            placed.append_piece(k, store)?;
        }
        Ok(())
    }
}

/// A [`SealedCut`] whose archive and document were checked by [`SealedCut::place`]: its pieces
/// are written only through it, one at a time, each checked again under the store's write lock
/// ([`PlacedCut::append_piece`]). It holds no `&Doc`, so a host can write the pieces off the
/// document's lock.
#[derive(Clone)]
pub struct PlacedCut<'a> {
    cut: &'a SealedCut,
    /// The store's MAC key and limits, as the place read them: each piece's predecessor is
    /// checked under them.
    key: MacKey,
    limits: Limits,
    /// The document's purge-start counter (shared with its twins and its forks at its version,
    /// detached or not) and its value at the place.
    purge_gen: Arc<AtomicU64>,
    captured_purge_gen: u64,
    /// The MAC of the archive's record `first - 1` at the place (none at index 0).
    prev_mac: Option<[u8; 16]>,
}

// no key and no record bytes
impl std::fmt::Debug for PlacedCut<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlacedCut")
            .field("cut", self.cut)
            .field("captured_purge_gen", &self.captured_purge_gen)
            .finish_non_exhaustive()
    }
}

impl PlacedCut<'_> {
    /// How many pieces: write each with [`PlacedCut::append_piece`], in order from 0.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cut.pieces.len()
    }

    /// Whether the cut has no piece.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cut.pieces.is_empty()
    }

    /// Append piece `index` at its own index, [`SealedCut::first`] plus `index`, under the
    /// store's own write lock (`&mut`), before the switch; its index is returned. Checks, in
    /// order, each refusal writing nothing:
    /// 1. no archive purge began since the place on the document or on a copy of it (a twin, or a
    ///    fork at its version, attached or detached with `Engine::into_independent`; `MPCE-E1081`):
    ///    a cut placed before a purge never lands, during it or after it;
    /// 2. the archive holds exactly the records before this piece
    ///    ([`ArchiveStoreError::IndexMismatch`]);
    /// 3. its last record is the one this piece follows: the record the place found before
    ///    piece 0, the piece before otherwise (by its MAC: `MPCE-E1043` for another store's
    ///    archive, `MPCE-E1046` else), so a piece swept and replaced between two transactions
    ///    stops the rest.
    pub fn append_piece(
        &self,
        index: usize,
        store: &mut dyn ArchiveStore,
    ) -> Result<ArchiveIndex, ArchiveError> {
        if self.purge_gen.load(Ordering::Acquire) != self.captured_purge_gen && !APPEND_IGNORES_GEN
        {
            return Err(refused(Refusal::ArchivePurgeInProgress));
        }
        let at = ArchiveIndex(store.len());
        let want = ArchiveIndex(self.cut.first.0.saturating_add(index as u64));
        let Some(piece) = self.cut.pieces.get(index) else {
            return Err(ArchiveStoreError::index_mismatch(at, want).into());
        };
        if at != want {
            return Err(ArchiveStoreError::index_mismatch(at, want).into());
        }
        let prev = match index.checked_sub(1) {
            None => self.prev_mac,
            Some(p) => self.cut.macs.get(p).copied(),
        };
        if let (Some(prev), Some(i)) = (prev, want.0.checked_sub(1)) {
            let found = verified(
                &self.key,
                &self.cut.line,
                &self.limits,
                i,
                &bytes_at(store, i)?,
            );
            if !found.is_some_and(|(_, mac)| same(&mac, &prev)) {
                return Err(mac_failure(store, &self.cut.line, &self.limits));
            }
        }
        Ok(store.append_sealed(piece)?)
    }
}

/// What the open keeps of one whole record: no document bytes.
pub(super) struct Piece {
    pub(super) mac: [u8; 16],
    pub(super) held: Held,
}

/// What a whole record is, by subtype.
pub(super) enum Held {
    Segment {
        base: ApplyPos,
        end: ApplyPos,
        /// Its first inner record, when that is a store header: the piece starts a generation.
        header: Option<Box<StoreHeader>>,
    },
    PurgeSeal(PurgeSealBody),
}

impl Held {
    fn of(body: ArchiveBody) -> Option<Held> {
        // no `_` arm: in one crate with the codec, whose kinds are these two, it is unreachable
        if let ArchiveBody::Segment(s) = body {
            return Some(Held::Segment {
                base: s.base,
                end: s.end,
                header: s.records.first().and_then(|r| header_of(r)),
            });
        }
        if let ArchiveBody::PurgeSeal(p) = body {
            return Some(Held::PurgeSeal(p));
        }
        None
    }
}

/// The archive as the open found it, judged and not touched.
pub(super) struct Judged {
    pub(super) anchor: AnchorExt,
    pub(super) pieces: Vec<Piece>,
    pub(super) opened: Opened,
    /// The last record is all there and nothing in it can be read, whatever stands before it: only
    /// an explicit call drops it.
    pub(super) unreadable: bool,
}

pub(super) const NO_ANCHOR: AnchorExt = AnchorExt {
    records: 0,
    segments: 0,
    end: 0,
    purge_epoch: 0,
    purge_at: 0,
    anchor_mac: ARCHIVE_CHAIN_START,
};

/// The anchor an ARCHIVED record 0 names: none with neither required bit 6 nor tag 2. One without the
/// other, a tag that doesn't read, or one that names no record is `MPCE-E1046`.
fn anchor_of(h: &StoreHeader) -> Result<Option<AnchorExt>, ArchiveRefusal> {
    let bit = h.required & FEATURE_REQUIRED_HISTORY_ARCHIVE != 0;
    match (bit, h.archive_anchor()) {
        (false, Ok(None)) => Ok(None),
        (true, Ok(Some(a))) if a.records >= 1 => Ok(Some(a)),
        _ => Err(ArchiveRefusal::SegmentMac),
    }
}

/// The anchor the live record 0 names (`None`: the store keeps no archive). Its own faults are the
/// live store's, and never blame the archive: a version this build doesn't know is `MPCE-E560`;
/// required bit 6 without tag 2 or tag 2 without the bit, a wrong length, a tag that names no record,
/// more segments than records, or a purge's position and no purge, is `MPCE-E563`. The load asks this
/// too, so it gives the same answer with no archive.
pub(crate) fn live_anchor(h: &StoreHeader) -> Result<Option<AnchorExt>, Refusal> {
    let bit = h.required & FEATURE_REQUIRED_HISTORY_ARCHIVE != 0;
    match (bit, h.archive_anchor()) {
        (false, Ok(None)) => Ok(None),
        (true, Ok(Some(a)))
            if a.records >= 1
                && a.segments <= a.records
                && (a.purge_epoch > 0 || a.purge_at == 0) =>
        {
            Ok(Some(a))
        }
        (_, Err(AnchorExtRefusal::Version)) => Err(Refusal::StoreNewerFeatures {
            unknown_required: FEATURE_REQUIRED_HISTORY_ARCHIVE,
        }),
        _ => Err(RECORD0),
    }
}

/// The live store starts where the archive its record 0 names ends, so the two histories meet.
/// Both numbers are the live store's own (its checkpoint's position is `base`), so a difference is
/// the store contradicting itself: `MPCE-E563`, with no archive needed to tell. The load asks this
/// too.
///
/// Exactly equal, while a cut is the only thing that archives. Once a merge can be archived (subtype
/// 0x02) one other case is right: from the merge until the next cut the live base is BELOW `end` on
/// purpose. It's allowed only with at least one 0x02 since the last 0x01, and only at an earlier
/// archived generation's base. A base ABOVE `end` is lost history, and is always refused.
pub(crate) fn based_at_end(anchor: &AnchorExt, base: ApplyPos) -> Result<(), Refusal> {
    if anchor.records > 0 && anchor.end != base.get() {
        return Err(RECORD0);
    }
    Ok(())
}

const RECORD0: Refusal = Refusal::LoadCheck {
    record: RecordIndex(0),
};

/// `h` naming `anchor`: required bit 6 and tag 2, beside what it holds.
pub(crate) fn naming(h: StoreHeader, anchor: &AnchorExt) -> StoreHeader {
    let mut ext = without_anchor(&h);
    let at = ext.partition_point(|e| e.tag < HEADER_EXT_ARCHIVE_ANCHOR);
    ext.insert(
        at,
        HeaderExt {
            tag: HEADER_EXT_ARCHIVE_ANCHOR,
            value: anchor.to_bytes().to_vec(),
        },
    );
    let required = h.required | FEATURE_REQUIRED_HISTORY_ARCHIVE;
    h.with_required(required).with_ext(ext)
}

/// Whether `anchor` may follow the one `h` names, asked by every writer of a new generation's
/// record 0: the position of the last finished purge (`purge_at`) and its epoch never go down, and
/// one moves only with the other. A load takes every purge after that position that nothing names
/// as unfinished, so a lower one asks for work already done, and a position moved without its
/// purge finished would forget one.
pub(crate) fn may_follow(h: &StoreHeader, anchor: &AnchorExt) -> Result<(), Refusal> {
    let old = live_anchor(h)?.unwrap_or(NO_ANCHOR);
    let kept = (anchor.purge_epoch, anchor.purge_at) == (old.purge_epoch, old.purge_at);
    if kept || (anchor.purge_epoch > old.purge_epoch && anchor.purge_at >= old.purge_at) {
        return Ok(());
    }
    Err(Refusal::Invariant {
        name: "an archive anchor's purge position moves up, and only with its epoch",
    })
}

/// `h`'s extensions but the archive's anchor.
pub(crate) fn without_anchor(h: &StoreHeader) -> Vec<HeaderExt> {
    let kept = |e: &&HeaderExt| e.tag != HEADER_EXT_ARCHIVE_ANCHOR;
    h.ext.iter().filter(kept).cloned().collect()
}

/// The records a cut at `end` drops (all of the generation it is made from, record 0 first),
/// sealed after the archive their own record 0 names. Reads no archive.
pub(crate) fn seal_dropped(
    config: &Config,
    records: Vec<Vec<u8>>,
    end: ApplyPos,
) -> Result<SealedCut, Refusal> {
    let base = base_of(&super::HeldRecords(&records));
    seal_records(config, records, base, end, piece_bytes()).map_err(|e| match e {
        ArchiveRefusal::Read(r) => r,
        _ => Refusal::Invariant {
            name: "an archiving store starts where its archive ends",
        },
    })
}

pub(crate) fn header_of(record: &[u8]) -> Option<Box<StoreHeader>> {
    match kind_of(record)? {
        Kind::Header(h) => Some(h),
        _ => None,
    }
}

pub(crate) fn lineage_of(h: &StoreHeader) -> Lineage {
    (h.key_check, h.secret_check, h.nonce)
}

/// The live store's record 0.
pub(crate) fn live_header(live: &dyn RecordSource) -> Result<Box<StoreHeader>, ArchiveRefusal> {
    live.read(RecordIndex(0))
        .as_deref()
        .and_then(header_of)
        .ok_or(ArchiveRefusal::Read(RECORD0))
}

/// The last position the live store holds.
pub(crate) fn applied_of(live: &dyn RecordSource) -> ApplyPos {
    (1..live.len())
        .rev()
        .find_map(
            |i| match live.read(RecordIndex(i)).as_deref().and_then(kind_of) {
                Some(Kind::Log(at) | Kind::Checkpoint(at)) => Some(at),
                _ => None,
            },
        )
        .unwrap_or(ApplyPos::ZERO)
}

fn record_mac(key: &MacKey, (kc, sc, nonce): &Lineage, covered: &[u8]) -> [u8; 16] {
    archive_record_mac(key, kc, sc, nonce, covered)
}

/// One piece sealed for index `index`, and its MAC.
pub(crate) fn seal_piece(
    key: &MacKey,
    line: &Lineage,
    limits: &Limits,
    index: u64,
    body: SegmentBody,
) -> Result<(Canonical, [u8; 16]), ArchiveRefusal> {
    seal_body(key, line, limits, index, ArchiveBody::Segment(body))
}

/// Any archive record sealed for index `index`, and its MAC.
pub(super) fn seal_body(
    key: &MacKey,
    line: &Lineage,
    limits: &Limits,
    index: u64,
    body: ArchiveBody,
) -> Result<(Canonical, [u8; 16]), ArchiveRefusal> {
    let encode = |r: &Record| {
        crate::codec::encode::record(r, limits)
            .map_err(|e| ArchiveRefusal::Read(Refusal::Decode(e)))
    };
    let mut rec = Record::new(
        Epoch::new(0),
        RecordBody::Archive(ArchiveRecord { index, body }),
    );
    let open = encode(&rec)?;
    let bytes = open.as_bytes();
    let covered = &bytes[..bytes.len().saturating_sub(MAC_AND_CRC)];
    let mac = record_mac(key, line, covered);
    rec.mac[..mac.len()].copy_from_slice(&mac);
    Ok((encode(&rec)?, mac))
}

/// One generation's records (record 0 first), cut into pieces of about `piece_bytes` and sealed
/// after the anchor their own record 0 names.
///
/// A piece closes too where what purges can make of its records, each one's ceiling
/// (`store::purge_room`) behind its length, and [`ARCHIVE_SEGMENT_FRAME_OVERHEAD`] would pass
/// `Limits::archive_record_bytes`: whatever is purged from a piece, it is still written whole. A
/// record that passes that by itself goes alone, as one past `piece_bytes` does: a checkpoint's
/// ceiling is within `Limits::record_bytes` (the cut's own check, `Doc::keep_archived`), and a log
/// record was stored with the room its erasure takes. At a piece's 1 MiB no log records come near
/// it at any limits; a checkpoint and the log records after it can. Each record is decoded once
/// more for its ceiling, where the cut seals: off the document's lock in the Swap, on the fork in
/// `Engine::cut`.
pub(crate) fn seal_records(
    config: &Config,
    records: Vec<Vec<u8>>,
    base: ApplyPos,
    end: ApplyPos,
    piece_bytes: usize,
) -> Result<SealedCut, ArchiveRefusal> {
    let key = mac_key(config)?;
    let header = records
        .first()
        .and_then(|r| header_of(r))
        .ok_or(ArchiveRefusal::Read(RECORD0))?;
    let line = lineage_of(&header);
    let mut anchor = anchor_of(&header)?.unwrap_or(NO_ANCHOR);
    based_at_end(&anchor, base).map_err(ArchiveRefusal::Read)?;
    let first = ArchiveIndex(anchor.records);
    let room = config
        .limits
        .archive_record_bytes
        .saturating_sub(ARCHIVE_SEGMENT_FRAME_OVERHEAD) as u64;
    let mut pieces = Vec::new();
    let mut macs = Vec::new();
    let mut from = base;
    let mut at = base;
    let mut checkpoint = None;
    let mut held: Vec<Vec<u8>> = Vec::new();
    // the piece's records as they are, and at their ceilings behind their lengths
    let (mut bytes, mut most) = (0usize, 0u64);
    let ceiling = |r: &[u8]| ceiling_of(r, &config.limits).map_err(ArchiveRefusal::Read);
    let mut left = records.into_iter().peekable();
    let mut next_most = left.peek().map_or(Ok(0), |r| ceiling(r))?;
    while let Some(r) = left.next() {
        match kind_of(&r) {
            Some(Kind::Log(p)) => at = p,
            Some(Kind::Checkpoint(_)) => checkpoint = Some(next_most),
            _ => {}
        }
        bytes = bytes.saturating_add(r.len());
        most = most.saturating_add(behind_length(next_most));
        held.push(r);
        next_most = left.peek().map_or(Ok(0), |r| ceiling(r))?;
        let full = left.peek().is_none_or(|next| {
            bytes.saturating_add(next.len()) > piece_bytes
                || most.saturating_add(behind_length(next_most)) > room
                || held.len() == MAX_ARCHIVE_SEGMENT_RECORDS
        });
        if !full {
            continue;
        }
        let to = if left.peek().is_none() { end } else { at };
        let body = SegmentBody {
            base: from,
            end: to,
            records: std::mem::take(&mut held),
        };
        let (piece, mac) = seal_piece(&key, &line, &config.limits, anchor.records, body)?;
        pieces.push(piece);
        macs.push(mac);
        anchor = AnchorExt {
            records: anchor.records + 1,
            segments: anchor.segments + 1,
            end: to.get(),
            purge_epoch: anchor.purge_epoch,
            purge_at: anchor.purge_at,
            anchor_mac: archive_chain_next(&key, &anchor.anchor_mac, &mac),
        };
        from = to;
        (bytes, most) = (0, 0);
    }
    Ok(SealedCut {
        first,
        line,
        pieces,
        macs,
        anchor,
        checkpoint,
    })
}

/// The whole archive record in `bytes`, its MAC checked for index `i` under `line`.
pub(super) fn verified(
    key: &MacKey,
    line: &Lineage,
    limits: &Limits,
    i: u64,
    bytes: &[u8],
) -> Option<(ArchiveBody, [u8; 16])> {
    let covered = bytes.get(..bytes.len().checked_sub(MAC_AND_CRC)?)?;
    let mac = record_mac(key, line, covered);
    let stored = bytes.get(covered.len()..)?.first_chunk::<16>()?;
    if !same(&mac, stored) && !planted(Plant::SkipRecordMac) {
        return None;
    }
    let rec = record_of(limits, bytes)?;
    (rec.index == i).then_some((rec.body, mac))
}

/// `limits` with room for `bytes`, an archive record as the host's store gives it: it may have been
/// written under higher limits than the ones in force, and a limit is never damage. What is written
/// back is held to the limits themselves.
fn reading(limits: &Limits, bytes: &[u8]) -> Limits {
    limits
        .with_record_bytes(limits.record_bytes.max(bytes.len()))
        .with_string_bytes_per_op(limits.string_bytes_per_op.max(bytes.len()))
}

/// The one archive record in `bytes`, with no MAC checked.
fn record_of(limits: &Limits, bytes: &[u8]) -> Option<ArchiveRecord> {
    let recs = crate::codec::Codec::decode_records(Untrusted(bytes), &reading(limits, bytes))
        .ok()?
        .into_vec();
    let [rec] = <[Record; 1]>::try_from(recs).ok()?;
    match rec.body {
        RecordBody::Archive(a) => Some(a),
        _ => None,
    }
}

/// [`record_of`], when it is a segment: its index and its fields.
pub(crate) fn segment_of(limits: &Limits, bytes: &[u8]) -> Option<(u64, SegmentBody)> {
    let rec = record_of(limits, bytes)?;
    match rec.body {
        ArchiveBody::Segment(s) => Some((rec.index, s)),
        _ => None,
    }
}

/// The bytes at `i`, below the store's own count.
pub(super) fn bytes_at(store: &dyn ArchiveStore, i: u64) -> Result<Vec<u8>, ArchiveError> {
    store
        .read_segment(ArchiveIndex(i))?
        .ok_or_else(|| ArchiveStoreError::io("a stored archive record is not there").into())
}

/// A record whose own MAC failed: another store's archive (`MPCE-E1043`) when the first segment's
/// header reads and names another lineage, else `MPCE-E1046`. It only picks the message.
fn mac_failure(store: &dyn ArchiveStore, line: &Lineage, limits: &Limits) -> ArchiveError {
    let first = match bytes_at(store, 0) {
        Ok(b) => b,
        Err(e) => return e,
    };
    let named = segment_of(limits, &first)
        .and_then(|(_, s)| s.records.first().and_then(|r| header_of(r)))
        .map(|h| lineage_of(&h));
    ArchiveError::Refused(match named {
        Some(l) if l != *line => ArchiveRefusal::OtherStore,
        _ => ArchiveRefusal::SegmentMac,
    })
}

/// The running chain and counts over the archive's first records `kept`, held against `anchor`.
///
/// The last purge seal's epoch and position are the anchor's (`MPCE-E1046`), and neither goes down
/// from one seal to the next.
///
/// A generation's first piece names the archive as it was just before it: its counts always, and
/// the chain's value unless a later purge rewrote a record before it (the purge seal says which),
/// which moved the chain and left this piece as it was.
fn chain_of(
    key: &MacKey,
    line: &Lineage,
    kept: &[Piece],
    anchor: &AnchorExt,
) -> Result<(), ArchiveRefusal> {
    // by record: the first record a purge sealed after it rewrote
    let mut first = u64::MAX;
    let mut rewrote: Vec<u64> = Vec::with_capacity(kept.len());
    for p in kept.iter().rev() {
        rewrote.push(first);
        if let Held::PurgeSeal(s) = &p.held {
            first = first.min(s.rewritten.first().copied().unwrap_or(u64::MAX));
        }
    }
    let counts = |a: &AnchorExt| (a.records, a.segments, a.end, (a.purge_epoch, a.purge_at));
    let mut run = NO_ANCHOR;
    let mut after_segment = false;
    for (p, rewrote) in kept.iter().zip(rewrote.iter().rev()) {
        let mut next = run;
        let sound = match &p.held {
            Held::Segment { base, end, header } => {
                next.segments += 1;
                next.end = end.get();
                let placed = match header {
                    Some(h) => {
                        let named = anchor_of(h)?.unwrap_or(NO_ANCHOR);
                        lineage_of(h) == *line
                            && counts(&named) == counts(&run)
                            && (*rewrote < run.records || same(&named.anchor_mac, &run.anchor_mac))
                    }
                    None => after_segment,
                };
                placed && (run.records == 0 || base.get() == run.end)
            }
            Held::PurgeSeal(s) => {
                next.purge_epoch = s.purge_epoch;
                next.purge_at = s.purge_at.get();
                run.records > 0
                    && s.purge_epoch == run.purge_epoch + 1
                    && next.purge_at >= run.purge_at
            }
        };
        if !sound {
            return Err(ArchiveRefusal::SegmentMac);
        }
        after_segment = matches!(p.held, Held::Segment { .. });
        next.records += 1;
        next.anchor_mac = archive_chain_next(key, &run.anchor_mac, &p.mac);
        run = next;
    }
    if counts(&run) != counts(anchor) || !same(&run.anchor_mac, &anchor.anchor_mac) {
        return Err(ArchiveRefusal::SegmentMac);
    }
    Ok(())
}

/// The archive's whole records in order, and what its last bytes hold when their write didn't
/// finish.
type WholeRecords = (Vec<Piece>, Option<TornArchive>);

/// The open's checks 1 to 5, which read the archive and the anchor alone: the records the anchor
/// names are there, each sealed for its place, and chain to it. The archive's whole records, those
/// past the anchor too, and its torn last bytes, which are always past it. `cancel` is polled
/// before each record (`MPCE-E1082`).
fn anchored(
    key: &MacKey,
    line: &Lineage,
    limits: &Limits,
    anchor: &AnchorExt,
    store: &dyn ArchiveStore,
    cancel: Option<&CutCancel>,
) -> Result<WholeRecords, ArchiveError> {
    let n = store.len();

    // 1. the anchor names records and there is no archive
    if anchor.records > 0 && n == 0 {
        return Err(ArchiveRefusal::Missing.into());
    }

    // 2. every whole record's own MAC; only the last bytes can be a write that stopped part way
    let mut pieces = Vec::new();
    let mut torn = None;
    for i in 0..n {
        cancel.map_or(Ok(()), CutCancel::poll).map_err(refused)?;
        let bytes = bytes_at(store, i)?;
        if i + 1 == n {
            torn = torn_archive(&bytes, &reading(limits, &bytes))
                .filter(|t| t.short || i >= anchor.records);
            if torn.is_some() {
                break;
            }
        }
        let read = verified(key, line, limits, i, &bytes);
        let Some((held, mac)) = read.and_then(|(b, mac)| Some((Held::of(b)?, mac))) else {
            return Err(mac_failure(store, line, limits));
        };
        pieces.push(Piece { mac, held });
    }

    // 3. the next purge's seal, one past the anchor: the archive was purged and the live store
    //    wasn't. Before the chain, which the purge's rewrites moved
    let whole = pieces.len() as u64;
    if let (None, Some(Held::PurgeSeal(s))) = (&torn, pieces.last().map(|p| &p.held)) {
        if whole == anchor.records + 1 && s.purge_epoch == anchor.purge_epoch + 1 {
            return Err(ArchiveRefusal::PurgeIncomplete.into());
        }
    }

    // 4. fewer whole records than the anchor names
    if whole < anchor.records {
        return Err(if torn.is_some() {
            ArchiveRefusal::Torn.into()
        } else {
            ArchiveRefusal::Behind.into()
        });
    }

    // 5. the running chain and the counts, against the live anchor
    let k = usize::try_from(anchor.records).map_err(|_| ArchiveRefusal::Behind)?;
    chain_of(key, line, pieces.split_at(k).0, anchor)?;
    Ok((pieces, torn))
}

/// The archive is exactly what `anchor` names, for a purge's scan, which has no live store at
/// hand: the open's checks 1 to 5 with their codes, and anything past the anchor (an unfinished
/// cut's whole or torn piece, which an open takes back) is `MPCE-E1045`. Nothing is written.
pub(super) fn exactly_anchored(
    key: &MacKey,
    line: &Lineage,
    limits: &Limits,
    anchor: &AnchorExt,
    store: &dyn ArchiveStore,
    cancel: &CutCancel,
) -> Result<(), ArchiveError> {
    let (pieces, torn) = anchored(key, line, limits, anchor, store, Some(cancel))?;
    if torn.is_some() || pieces.len() as u64 > anchor.records {
        return Err(ArchiveRefusal::Ahead.into());
    }
    Ok(())
}

/// Every check of the open, in its one order; nothing is written.
fn judge(
    config: &Config,
    live: &dyn RecordSource,
    store: &dyn ArchiveStore,
) -> Result<Judged, ArchiveError> {
    let key = mac_key(config)?;
    let header = live_header(live)?;
    let anchor = live_anchor(&header)
        .map_err(ArchiveRefusal::Read)?
        .unwrap_or(NO_ANCHOR);
    based_at_end(&anchor, base_of(live)).map_err(ArchiveRefusal::Read)?;
    let line = lineage_of(&header);
    let limits = &config.limits;

    // 1 to 5, against the anchor
    let (pieces, torn) = anchored(&key, &line, limits, &anchor, store, None)?;
    let whole = pieces.len() as u64;
    let k = usize::try_from(anchor.records).map_err(|_| ArchiveRefusal::Behind)?;
    let extra = pieces.split_at(k).1;

    // 6. records past the anchor: one unfinished cut of this very live store, or nothing
    let mut at_end = anchor.end;
    for (j, p) in extra.iter().enumerate() {
        let Held::Segment { base, end, header } = &p.held else {
            return Err(ArchiveRefusal::Ahead.into());
        };
        let starts = header.is_some() == (j == 0);
        let follows = (j == 0 && anchor.records == 0) || base.get() == at_end;
        if !(starts && follows) {
            return Err(ArchiveRefusal::Ahead.into());
        }
        at_end = end.get();
    }
    let mut at = 0u64;
    for i in anchor.records..whole {
        let read = verified(&key, &line, limits, i, &bytes_at(store, i)?);
        let Some((ArchiveBody::Segment(s), _)) = read else {
            return Err(ArchiveRefusal::SegmentMac.into());
        };
        at = held_by_live(live, at, s.records.iter().map(Some))?;
    }
    let mut unreadable = false;
    if let Some(t) = &torn {
        // all its bytes are there: what it says it holds must be the live store's too
        if let (false, Some((count, end))) = (t.short, t.counts) {
            if at.saturating_add(count) > live.len() || end > applied_of(live) {
                return Err(ArchiveRefusal::Ahead.into());
            }
        }
        held_by_live(live, at, t.records.iter().map(Option::as_ref))?;
        unreadable = !t.short && t.records.iter().all(Option::is_none);
    }
    let opened = match (extra.is_empty(), torn.is_some()) {
        (true, false) => Opened::Exact,
        (true, true) => Opened::TruncatedTorn,
        (false, _) => Opened::TruncatedOne,
    };
    Ok(Judged {
        anchor,
        pieces,
        opened,
        unreadable,
    })
}

/// `records` are the live store's own from `at` on, byte for byte, where they can be read: the
/// next place after them, else `MPCE-E1045`.
fn held_by_live<'a>(
    live: &dyn RecordSource,
    at: u64,
    records: impl Iterator<Item = Option<&'a Vec<u8>>>,
) -> Result<u64, ArchiveRefusal> {
    let mut at = at;
    for r in records {
        if r.is_some_and(|r| live.read(RecordIndex(at)).as_deref() != Some(r.as_slice())) {
            return Err(ArchiveRefusal::Ahead);
        }
        at += 1;
    }
    Ok(at)
}

/// A bug a test row arms on its own thread, to show that the row catches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plant {
    /// No archive record's own MAC is checked.
    SkipRecordMac,
}

/// No bug is ever armed outside a test build.
pub(super) fn planted(_: Plant) -> bool {
    false
}

impl HistoryArchive {
    /// Open a stored archive beside its live store, whose record 0 names what the archive holds.
    /// The caller loads the live store too: that load is what checks record 0 itself.
    ///
    /// The live store's own record 0 is asked first (`MPCE-E560`, `MPCE-E563`, the second also when
    /// the store doesn't start where the archive it names ends). Then the archive's checks, in this
    /// order, the first to fail answering: the archive is missing
    /// (`MPCE-E1041`); a record's own MAC fails (`MPCE-E1043` when the archive is another
    /// store's, else `MPCE-E1046`); fewer whole records than the anchor names (`MPCE-E1042` when
    /// a torn record stands there, else `MPCE-E1044`); the chain or the counts aren't the
    /// anchor's (`MPCE-E1046`); more records than one unfinished cut of this live store leaves
    /// (`MPCE-E1045`); a last record past the anchor that is all there and can't be read at all
    /// (`MPCE-E1042`). Only such a cut is taken back, after every check has passed. On any
    /// refusal neither store is touched.
    pub fn open_store(
        config: &Config,
        live: &dyn RecordSource,
        store: &mut dyn ArchiveStore,
    ) -> Result<Opened, ArchiveError> {
        let j = judge(config, live, store)?;
        if j.unreadable {
            return Err(ArchiveRefusal::TornUnreadable.into());
        }
        if j.opened != Opened::Exact {
            store.truncate_tail(j.anchor.records)?;
        }
        Ok(j.opened)
    }

    /// The way out of [`ArchiveRefusal::TornUnreadable`]: drop the ONE last record past what the
    /// live store names, when all its bytes are there and nothing in it can be read. Whole pieces
    /// before it must be the live store's, and stay: the next open takes them back. Every check
    /// of the open runs first, with its own refusals. `true`: the record was dropped, so open
    /// again. `false`: the archive is exactly what the live store names, so there is nothing to
    /// drop. Calling it twice is safe. Any other record past the anchor is `MPCE-E1045`, with
    /// nothing changed.
    ///
    /// A host that restarts after a crash may call this by itself: the live store still holds
    /// everything that was in the record. After a restore from a backup it MUST NOT: the record
    /// may be the only copy of what it holds.
    pub fn drop_unreadable_tail(
        config: &Config,
        live: &dyn RecordSource,
        store: &mut dyn ArchiveStore,
    ) -> Result<bool, ArchiveError> {
        let j = judge(config, live, store)?;
        if j.opened == Opened::Exact {
            return Ok(false);
        }
        if !j.unreadable {
            return Err(ArchiveRefusal::Ahead.into());
        }
        store.truncate_tail(j.pieces.len() as u64)?;
        Ok(true)
    }
}

/// The open's every check, for a read: the archive must be exactly what the live store names. Its
/// own codes as the open gives them, and the two shapes an open would take back are a read's
/// refusals (`MPCE-E1045` past the anchor, `MPCE-E1042` torn).
pub(super) fn exact(
    config: &Config,
    live: &dyn RecordSource,
    store: &dyn ArchiveStore,
) -> Result<Judged, ArchiveError> {
    let j = judge(config, live, store)?;
    if j.unreadable {
        return Err(ArchiveRefusal::TornUnreadable.into());
    }
    match j.opened {
        Opened::Exact => Ok(j),
        Opened::TruncatedOne => Err(ArchiveRefusal::Ahead.into()),
        Opened::TruncatedTorn => Err(ArchiveRefusal::Torn.into()),
    }
}
