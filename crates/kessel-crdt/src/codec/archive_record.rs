//! The history archive's stored bytes (feature `unstable-history-archive`): the `0x08` record's
//! body and the live header's archive anchor (extension tag 2).
//!
//! Body: `subtype u8, archive_index varint, fields, record_mac bytes[16]`. Subtype `0x01`, a
//! history segment: `base varint, end varint, inner_count varint, lp(record)*`.
//! Subtype `0x05`, a purge seal: `purge_epoch varint, purge_at varint, rewritten_count varint,
//! archive_index varint*`.
//! Any other subtype is refused (`MPCE-E165`): `0x02` to `0x04` are claimed and not built.

use crate::codec::cursor::{Budget, Reader, Writer};
use crate::codec::format::{
    StoreHeader, ENGINE_NAME, HEADER_EXT_ARCHIVE_ANCHOR, STORE_FORMAT, STORE_MAGIC,
};
use crate::codec::id::ApplyPos;
use crate::codec::record::{read_frame, KIND_ARCHIVE, MIN_RECORD_BYTES, RECORD_MAC_BYTES};
use crate::codec::{DecodeRefusal, Limits};

#[cfg(feature = "unstable-history-archive")]
const ARCHIVE_SUBTYPE_SEGMENT: u8 = 0x01;
#[cfg(feature = "unstable-history-archive")]
const ARCHIVE_SUBTYPE_PURGE_SEAL: u8 = 0x05;

/// The most records one history segment holds.
pub const MAX_ARCHIVE_SEGMENT_RECORDS: usize = 65_536;

/// One archive record's body, its MAC left out ([`crate::codec::Record::mac`]'s first 16 bytes).
#[derive(Clone, PartialEq, Eq)]
pub struct ArchiveRecord {
    /// The record's dense index in its archive, from 0.
    pub index: u64,
    /// What it holds.
    pub body: ArchiveBody,
}

/// An archive record's fields, by subtype.
#[non_exhaustive]
#[derive(Clone, PartialEq, Eq)]
pub enum ArchiveBody {
    /// Subtype `0x01`: one cut's dropped records, verbatim.
    Segment(SegmentBody),
    /// Subtype `0x05`: a purge of the archive is complete up to here.
    PurgeSeal(PurgeSealBody),
}

/// A purge seal's fields: no document content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PurgeSealBody {
    /// Which purge of this archive it seals, from 1.
    pub purge_epoch: u64,
    /// The apply position of the last `Segment::TextPurge` whose targets epoch `purge_epoch`, or an
    /// earlier one, names, and before any `Segment::TextPurge` that only a later epoch names: the
    /// anchor's [`AnchorExt::purge_at`] once this purge is finished.
    pub purge_at: ApplyPos,
    /// The archive records the purge rewrote, strictly ascending, each below the seal's own index.
    pub rewritten: Vec<u64>,
}

/// A history segment's fields.
#[derive(Clone, PartialEq, Eq)]
pub struct SegmentBody {
    /// The position that generation started from.
    pub base: ApplyPos,
    /// The cut's position.
    pub end: ApplyPos,
    /// The records, each one whole canonical store record: 1 to [`MAX_ARCHIVE_SEGMENT_RECORDS`].
    pub records: Vec<Vec<u8>>,
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for ArchiveRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArchiveRecord")
            .field("index", &self.index)
            .field("body", &self.body)
            .finish()
    }
}

impl std::fmt::Debug for ArchiveBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArchiveBody::Segment(s) => f.debug_tuple("Segment").field(s).finish(),
            ArchiveBody::PurgeSeal(p) => f.debug_tuple("PurgeSeal").field(p).finish(),
        }
    }
}

impl std::fmt::Debug for SegmentBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentBody")
            .field("base", &self.base)
            .field("end", &self.end)
            .field("records", &self.records.len())
            .finish()
    }
}

/// A record's body up to its MAC. Every count and length is bounded before anything is allocated;
/// each inner record goes through the strict record decoder, one whole record of another kind (an
/// archive record inside an archive record is refused at its kind byte, so nothing nests).
pub(crate) fn read(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<ArchiveRecord, DecodeRefusal> {
    let sat = r.offset();
    let subtype = r.u8()?;
    if subtype != ARCHIVE_SUBTYPE_SEGMENT && subtype != ARCHIVE_SUBTYPE_PURGE_SEAL {
        return Err(DecodeRefusal::UnknownField { at: sat });
    }
    let index = r.varint()?;
    let body = match subtype {
        ARCHIVE_SUBTYPE_PURGE_SEAL => ArchiveBody::PurgeSeal(read_seal(r, index, budget)?),
        _ => ArchiveBody::Segment(read_segment(r, limits, budget)?),
    };
    Ok(ArchiveRecord { index, body })
}

/// A purge seal's fields, in the archive record at `index`: the epoch is at least 1, and it names
/// only records before it, strictly ascending (so at most `index` of them).
fn read_seal(
    r: &mut Reader<'_>,
    index: u64,
    budget: &mut Budget,
) -> Result<PurgeSealBody, DecodeRefusal> {
    let purge_epoch = r.js_nonzero()?;
    let purge_at = ApplyPos::new(r.js()?);
    let n = r.count(1, index, "archive_purge_records")?;
    let mut rewritten: Vec<u64> = budget.vec(n)?;
    for _ in 0..n {
        let at = r.offset();
        let i = r.varint()?;
        if i >= index || rewritten.last().is_some_and(|&p| p >= i) {
            return Err(DecodeRefusal::NonCanonical { at });
        }
        rewritten.push(i);
    }
    Ok(PurgeSealBody {
        purge_epoch,
        purge_at,
        rewritten,
    })
}

fn read_segment(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<SegmentBody, DecodeRefusal> {
    let base = ApplyPos::new(r.js()?);
    let eat = r.offset();
    let end = ApplyPos::new(r.js()?);
    if end < base {
        return Err(DecodeRefusal::NonCanonical { at: eat });
    }
    let cat = r.offset();
    let n = r.count(
        MIN_RECORD_BYTES.saturating_add(1),
        MAX_ARCHIVE_SEGMENT_RECORDS as u64,
        "archive_segment_records",
    )?;
    if n == 0 {
        return Err(DecodeRefusal::NonCanonical { at: cat });
    }
    let mut records: Vec<Vec<u8>> = budget.vec(n)?;
    for _ in 0..n {
        let len = r.varint()?;
        let len = usize::try_from(len)
            .ok()
            .filter(|&l| l <= r.remaining())
            .ok_or(DecodeRefusal::CountOverBound {
                bound: "bytes_remaining",
            })?;
        let at = r.offset();
        let raw = r.bytes(len)?;
        one_record(raw, at, limits)?;
        budget.charge(len)?;
        records.push(raw.to_vec());
    }
    Ok(SegmentBody { base, end, records })
}

/// `raw` is exactly one whole store record, not an archive record.
fn one_record(raw: &[u8], at: usize, limits: &Limits) -> Result<(), DecodeRefusal> {
    let mut f = Reader::new(raw, 0);
    if read_frame(raw, &mut f, 0, limits, false)?.kind == KIND_ARCHIVE {
        return Err(DecodeRefusal::UnknownField { at });
    }
    f.finish()?;
    crate::codec::record::decode_records(raw, limits).map(|_| ())
}

/// What an unfinished write can leave of one archive segment record.
pub struct TornArchive {
    /// The bytes stop before the length the record's frame names. `false`: they are all there and
    /// damaged (a file system may keep a file's length and lose its last bytes).
    pub short: bool,
    /// How many records it says it holds, and its end position, when both can be read.
    pub counts: Option<(u64, ApplyPos)>,
    /// Its inner records by place, as far as their places can be read; `None` for one whose own
    /// bytes are damaged.
    pub records: Vec<Option<Vec<u8>>>,
}

// no record bytes: they hold the document's content
impl std::fmt::Debug for TornArchive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TornArchive")
            .field("short", &self.short)
            .field("counts", &self.counts)
            .field("records", &self.records.len())
            .finish()
    }
}

/// What `raw`, the last bytes of an archive, still holds when its write didn't finish: `None` when
/// it is a whole record, or one of a format this build doesn't know. Nothing here is checked
/// against a MAC: the caller compares every record with bytes it trusts.
pub fn torn_archive(raw: &[u8], limits: &Limits) -> Option<TornArchive> {
    let mut f = Reader::new(raw, 0);
    let short = match read_frame(raw, &mut f, 0, limits, false) {
        Ok(_) => return None,
        Err(DecodeRefusal::Truncated { .. }) => true,
        Err(_) => false,
    };
    // another format isn't damage; a lost (zero) one is
    let format = raw
        .strip_prefix(&STORE_MAGIC)
        .and_then(|b| b.first_chunk::<2>())
        .map_or(0, |b| u16::from_le_bytes(*b));
    if format != 0 && format != STORE_FORMAT {
        return None;
    }
    let mut out = TornArchive {
        short,
        counts: None,
        records: Vec::new(),
    };
    // the first field the bytes don't hold ends the walk
    let _ = torn_inner(raw, limits, &mut out);
    Some(out)
}

/// What can be read of an unfinished segment record, into `out`.
fn torn_inner(raw: &[u8], limits: &Limits, out: &mut TornArchive) -> Result<(), DecodeRefusal> {
    let mut r = Reader::new(raw, 0);
    r.bytes(STORE_MAGIC.len())?;
    r.u16_le()?;
    r.bytes(ENGINE_NAME.len())?;
    r.js()?; // the epoch
    let at = r.offset();
    if r.u8()? != KIND_ARCHIVE {
        return Err(DecodeRefusal::UnknownField { at });
    }
    r.varint()?; // the body's length
    let at = r.offset();
    if r.u8()? != ARCHIVE_SUBTYPE_SEGMENT {
        return Err(DecodeRefusal::UnknownField { at });
    }
    r.varint()?; // the index and the base
    r.js()?;
    let end = ApplyPos::new(r.js()?);
    let n = r.varint()?;
    out.counts = Some((n, end));
    for _ in 0..n.min(MAX_ARCHIVE_SEGMENT_RECORDS as u64) {
        let at = r.offset();
        let len = usize::try_from(r.varint()?).map_err(|_| DecodeRefusal::Truncated { at })?;
        // no record is this small: the length is lost, and every later place with it
        if len < MIN_RECORD_BYTES || len > r.remaining() {
            return Err(DecodeRefusal::Truncated { at });
        }
        let at = r.offset();
        let rec = r.bytes(len)?;
        let whole = one_record(rec, at, limits).is_ok();
        out.records.push(whole.then(|| rec.to_vec()));
    }
    Ok(())
}

/// The body and its MAC.
pub(crate) fn write(w: &mut Writer, rec: &ArchiveRecord, mac: &[u8; RECORD_MAC_BYTES]) {
    match &rec.body {
        ArchiveBody::Segment(s) => {
            w.u8(ARCHIVE_SUBTYPE_SEGMENT);
            w.varint(rec.index);
            w.varint(s.base.get());
            w.varint(s.end.get());
            w.varint(s.records.len() as u64);
            for r in &s.records {
                w.lp(r);
            }
        }
        ArchiveBody::PurgeSeal(p) => {
            w.u8(ARCHIVE_SUBTYPE_PURGE_SEAL);
            w.varint(rec.index);
            w.varint(p.purge_epoch);
            w.varint(p.purge_at.get());
            w.varint(p.rewritten.len() as u64);
            for i in &p.rewritten {
                w.varint(*i);
            }
        }
    }
    w.bytes(mac);
}

/// The archive anchor's first byte.
#[cfg(feature = "unstable-history-archive")]
const ARCHIVE_ANCHOR_VERSION: u8 = 1;

/// The archive anchor's size in the header: 57 bytes.
pub const ARCHIVE_ANCHOR_BYTES: usize = 57;

/// What a live store's record 0 says its archive holds (extension tag 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnchorExt {
    /// Every archive record, of any subtype.
    pub records: u64,
    /// The history segments among them.
    pub segments: u64,
    /// The last segment's end (with no segment, the live generation's base).
    pub end: u64,
    /// How many purges rewrote the archive.
    pub purge_epoch: u64,
    /// The apply position of the last `Segment::TextPurge` whose targets epoch `purge_epoch`, or an
    /// earlier one, names, and before any `Segment::TextPurge` that only a later epoch names; 0 when
    /// `purge_epoch` is 0. It stops before one that nothing names yet too: such a purge isn't
    /// finished. The archive's last purge seal has the same (`PurgeSealBody::purge_at`). It never
    /// goes down from one generation to the next.
    pub purge_at: u64,
    /// The running chain over every record's MAC, in order: its last value.
    pub anchor_mac: [u8; 16],
}

/// Why extension tag 2's value isn't an anchor this build reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorExtRefusal {
    /// Not 57 bytes (`MPCE-E563`).
    Length,
    /// Another version (`MPCE-E560`).
    Version,
}

impl AnchorExt {
    /// Its 57 bytes: `version u8 (= 1), records, segments, end, purge_epoch, purge_at (u64 LE each),
    /// anchor_mac`.
    pub fn to_bytes(&self) -> [u8; ARCHIVE_ANCHOR_BYTES] {
        let mut w = Writer::with_capacity(ARCHIVE_ANCHOR_BYTES);
        w.u8(ARCHIVE_ANCHOR_VERSION);
        for v in [
            self.records,
            self.segments,
            self.end,
            self.purge_epoch,
            self.purge_at,
        ] {
            w.bytes(&v.to_le_bytes());
        }
        w.bytes(&self.anchor_mac);
        let mut out = [0; ARCHIVE_ANCHOR_BYTES];
        for (o, b) in out.iter_mut().zip(&w.out) {
            *o = *b;
        }
        out
    }

    /// From extension tag 2's value. The version is read first, so a longer later version is
    /// another version and not a bad length.
    pub fn from_bytes(b: &[u8]) -> Result<AnchorExt, AnchorExtRefusal> {
        let (v, rest) = b.split_first().ok_or(AnchorExtRefusal::Length)?;
        if *v != ARCHIVE_ANCHOR_VERSION {
            return Err(AnchorExtRefusal::Version);
        }
        if rest.len() != ARCHIVE_ANCHOR_BYTES.saturating_sub(1) {
            return Err(AnchorExtRefusal::Length);
        }
        let (records, rest) = u64_of(rest)?;
        let (segments, rest) = u64_of(rest)?;
        let (end, rest) = u64_of(rest)?;
        let (purge_epoch, rest) = u64_of(rest)?;
        let (purge_at, rest) = u64_of(rest)?;
        Ok(AnchorExt {
            records,
            segments,
            end,
            purge_epoch,
            purge_at,
            anchor_mac: <[u8; 16]>::try_from(rest).map_err(|_| AnchorExtRefusal::Length)?,
        })
    }
}

impl StoreHeader {
    /// The archive anchor in extension tag 2 (`None`: the header has no such tag).
    pub fn archive_anchor(&self) -> Result<Option<AnchorExt>, AnchorExtRefusal> {
        self.ext
            .iter()
            .find(|e| e.tag == HEADER_EXT_ARCHIVE_ANCHOR)
            .map(|e| AnchorExt::from_bytes(&e.value))
            .transpose()
    }
}

/// The next u64 (little-endian) and the bytes after it.
fn u64_of(b: &[u8]) -> Result<(u64, &[u8]), AnchorExtRefusal> {
    let (v, rest) = b.split_first_chunk::<8>().ok_or(AnchorExtRefusal::Length)?;
    Ok((u64::from_le_bytes(*v), rest))
}
