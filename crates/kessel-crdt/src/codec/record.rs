//! Store records: a header, a kind, a
//! length-prefixed body and a CRC-32C.

use crate::codec::body::{read_body, write_body, Body, BodyKind};
use crate::codec::cursor::{Budget, Reader, Writer};
use crate::codec::format::{
    HeaderExt, RecordHeader, RecordIndex, RecordKind, StoreHeader, ENGINE_NAME,
    FEATURE_REQUIRED_STAMPED_LOG, MAX_HEADER_EXTS, MAX_HEADER_EXT_BYTES, STORE_FORMAT, STORE_MAGIC,
};
use crate::codec::frame::short_magic;
use crate::codec::id::{ApplyPos, Epoch};
use crate::codec::{DecodeRefusal, Limits};

const KIND_LOG: u8 = 0x01;
pub(crate) const KIND_CHECKPOINT: u8 = 0x02;
const KIND_COMPACTION: u8 = 0x03;
const KIND_HEADER: u8 = 0x04;
const KIND_CHECKPOINT_PART: u8 = 0x05;
const KIND_STAMPED_LOG: u8 = 0x06; // stamped-log stores (required bit 3)
const KIND_STABLE: u8 = 0x07; // an S record (stamped-log stores)
#[cfg(feature = "unstable-history-archive")]
// an archive record
pub(crate) const KIND_ARCHIVE: u8 = 0x08;
#[cfg(feature = "unstable-history-archive")]
// a purge in progress
const KIND_PURGE_PENDING: u8 = 0x09;

/// The least bytes a header extension takes: tag 1, length 1, one byte.
pub(crate) const MIN_EXT_BYTES: usize = 3;

/// The least bytes a record takes: header 10, epoch 1, kind 1, len 1, checksum 4, and a
/// compaction body of 2 (a header body is ≥ 35, a log body ≥ 7).
pub(crate) const MIN_RECORD_BYTES: usize = 19;

/// What a record holds.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordBody {
    /// One applied change (local, or a merged update's changes) and its permanent apply
    /// position.
    Log {
        /// The change's position in this document's apply order.
        at: ApplyPos,
        /// Its events.
        body: Body,
    },
    /// A purge compaction marker: the records it rewrote, strictly ascending.
    ///
    /// In a stamped-log store (required bit 3) the
    /// marker is sealed: `macs` holds each rewritten record's new MAC, in the same order, and the
    /// marker carries its own chained MAC ([`Record::mac`]'s first [`RECORD_MAC_BYTES`]), as a
    /// stamped log record does. The two forms are told apart by length: after the indices, nothing
    /// (`macs` is `None`), or exactly `16 · (n + 1)` bytes. Which form a store may hold is the
    /// store's rule (`MPCE-E577`), not the codec's.
    Compaction {
        /// The rewritten records (at least one).
        rewritten: Vec<RecordIndex>,
        /// The sealed form: each rewritten record's new MAC, in `rewritten`'s order.
        macs: Option<Vec<[u8; RECORD_MAC_BYTES]>>,
    },
    /// The store header (P-a): record 0 of a record sequence. The record header's epoch is
    /// the store's incarnation.
    Header(StoreHeader),
    /// A checkpoint: the document's state at its position; the log records after it continue
    /// from there.
    Checkpoint(crate::codec::Checkpoint),
    /// A checkpoint whose record 1 holds structured roots' sections or continues into part
    /// records (sections `0x03` and `0x04` after the first two). One with neither is a
    /// [`RecordBody::Checkpoint`], byte for byte; the encoder refuses it in this form.
    /// Engine-internal (no stability promise).
    #[doc(hidden)]
    StructuredCheckpoint(crate::codec::engine_internal::ckpt::StructuredCheckpoint),
    /// A text checkpoint record validated with no run built (what
    /// `engine_internal::ckpt_stream::validate_entry` gives a load's first pass): its graph section
    /// and per root its counts. Never decoded from bytes and never encoded (the encoder refuses
    /// it: it writes the head with no runs, which decodes to another body). Engine-internal (no
    /// stability promise).
    #[doc(hidden)]
    CheckpointHead(crate::codec::engine_internal::ckpt_stream::CheckpointHead),
    /// A history archive record (kind `0x08`): valid only in an archive, never in a live store
    /// (`MPCE-E577` there).
    #[cfg(feature = "unstable-history-archive")]
    Archive(crate::codec::archive_record::ArchiveRecord),
    /// A purge in progress (kind `0x09`): valid only in a live store whose history archive has
    /// started (`MPCE-E577` anywhere else). Its chained MAC is [`Record::mac`]'s first
    /// [`RECORD_MAC_BYTES`].
    #[cfg(feature = "unstable-history-archive")]
    PurgePending(crate::codec::purge_pending::PurgePendingBody),
    /// A `checkpoint_part` record (kind `0x05`): record 1 + `index` of a checkpoint.
    /// Engine-internal (no stability promise).
    #[doc(hidden)]
    CheckpointPart(crate::codec::engine_internal::ckpt::CheckpointPart),
    /// A stamped log record (kind `0x06`; stores with required bit 3,
    /// [`crate::codec::format::FEATURE_REQUIRED_STAMPED_LOG`]): a [`RecordBody::Log`] that names the S
    /// record it was admitted under, and carries its chained MAC ([`Record::mac`]'s first
    /// [`RECORD_MAC_BYTES`]).
    StampedLog {
        /// The change's position in this document's apply order.
        at: ApplyPos,
        /// The S record (an earlier [`RecordBody::Stable`] of this store) it was admitted under.
        stable: RecordIndex,
        /// Its events.
        body: Body,
    },
    /// An S record (kind `0x07`; stores with required bit 3): the stability frontier S as the
    /// admitter set it, written when S advances, before any record admitted under it. Its chained
    /// MAC is [`Record::mac`]'s first [`RECORD_MAC_BYTES`].
    Stable {
        /// S's maximal events, one per agent, strictly ascending by agent.
        frontier: Vec<crate::codec::id::EventId>,
    },
}

impl RecordBody {
    /// A checkpoint's text part, plain or with structured sections (engine-internal).
    #[doc(hidden)]
    pub fn checkpoint(&self) -> Option<&crate::codec::Checkpoint> {
        match self {
            RecordBody::Checkpoint(c) => Some(c),
            RecordBody::StructuredCheckpoint(s) => Some(&s.text),
            _ => None,
        }
    }

    /// [`RecordBody::checkpoint`], mutable (a purge rewrites the text part; engine-internal).
    #[doc(hidden)]
    pub fn checkpoint_mut(&mut self) -> Option<&mut crate::codec::Checkpoint> {
        match self {
            RecordBody::Checkpoint(c) => Some(c),
            RecordBody::StructuredCheckpoint(s) => Some(&mut s.text),
            _ => None,
        }
    }
}

/// One store record: its header (constant fields plus the epoch) and its body.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    /// The magic bytes [`crate::codec::format::STORE_MAGIC`], the format, the engine name bytes
    /// [`crate::codec::format::ENGINE_NAME`] and the epoch. The encoder refuses any other
    /// magic, format or engine.
    pub header: RecordHeader,
    /// What it holds.
    pub body: RecordBody,
    /// A checkpoint record's keyed MAC, on record 1 and on each of its
    /// parts: the last [`CHECKPOINT_MAC_BYTES`] of its payload, over every byte of the record
    /// before it (its header, kind, length and the whole body). The codec only frames it: the
    /// key and the check are `kessel-crdt`'s (a checkpoint is laid out only after its MACs verify).
    /// All zero, and not encoded, for every other kind.
    pub mac: [u8; CHECKPOINT_MAC_BYTES],
}

/// The length of a checkpoint record's MAC (HMAC-SHA-256, untruncated).
pub const CHECKPOINT_MAC_BYTES: usize = 32;

/// The length of a stamped log record's or S record's chained MAC (HMAC-SHA-256 truncated to
/// 128 bits): the last bytes of its payload.
pub const RECORD_MAC_BYTES: usize = 16;

impl Record {
    /// A record of this build's format, engine and magic (a checkpoint's MAC all zero: the
    /// store seals it).
    pub fn new(epoch: Epoch, body: RecordBody) -> Record {
        Record {
            header: RecordHeader {
                magic: STORE_MAGIC,
                format: STORE_FORMAT,
                engine: ENGINE_NAME,
                epoch,
            },
            body,
            mac: [0; CHECKPOINT_MAC_BYTES],
        }
    }

    /// For an encoded checkpoint record (`bytes`, one whole record): the bytes its MAC covers
    /// (everything before the MAC) and the MAC; `None` for anything shorter than a MAC and a
    /// checksum.
    pub fn checkpoint_mac_split(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
        let end = bytes.len().checked_sub(4)?;
        let start = end.checked_sub(CHECKPOINT_MAC_BYTES)?;
        Some((bytes.get(..start)?, bytes.get(start..end)?))
    }

    /// An encoded checkpoint record (`open`, from the encoder, its MAC all zero) with `mac` in
    /// place and its checksum over it, without encoding it again; `None` for anything shorter
    /// than a MAC and a checksum.
    pub fn seal_encoded(
        open: crate::codec::Canonical,
        mac: &[u8; CHECKPOINT_MAC_BYTES],
    ) -> Option<crate::codec::Canonical> {
        let mut v = open.into_vec();
        let end = v.len().checked_sub(4)?;
        let start = end.checked_sub(CHECKPOINT_MAC_BYTES)?;
        v.get_mut(start..end)?.copy_from_slice(mac);
        let crc = crc32c(v.get(..end)?);
        v.get_mut(end..)?.copy_from_slice(&crc.to_le_bytes());
        Some(crate::codec::Canonical::new(v))
    }

    /// For an encoded stamped log or S record (`bytes`, one whole record): the bytes its chained
    /// MAC covers (everything before the MAC) and the MAC; `None` for anything shorter than a MAC
    /// and a checksum.
    pub fn record_mac_split(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
        let end = bytes.len().checked_sub(4)?;
        let start = end.checked_sub(RECORD_MAC_BYTES)?;
        Some((bytes.get(..start)?, bytes.get(start..end)?))
    }

    /// An encoded stamped log or S record (`open`, its MAC all zero) with `mac` in place and its
    /// checksum over it; `None` for anything shorter than a MAC and a checksum.
    pub fn seal_record_encoded(
        open: crate::codec::Canonical,
        mac: &[u8; RECORD_MAC_BYTES],
    ) -> Option<crate::codec::Canonical> {
        let mut v = open.into_vec();
        let end = v.len().checked_sub(4)?;
        let start = end.checked_sub(RECORD_MAC_BYTES)?;
        v.get_mut(start..end)?.copy_from_slice(mac);
        let crc = crc32c(v.get(..end)?);
        v.get_mut(end..)?.copy_from_slice(&crc.to_le_bytes());
        Some(crate::codec::Canonical::new(v))
    }

    /// Whether `entry`, one whole encoded record, carries the checksum of its own bytes (the
    /// trailing CRC-32C over everything before it): what a decode checks first, without decoding.
    /// `false` for anything shorter than a checksum.
    pub fn checksum_ok(entry: &[u8]) -> bool {
        let Some(end) = entry.len().checked_sub(4) else {
            return false;
        };
        match (entry.get(..end), entry.get(end..)) {
            (Some(covered), Some(&[a, b, c, d])) => {
                crc32c(covered) == u32::from_le_bytes([a, b, c, d])
            }
            _ => false,
        }
    }

    /// Its kind.
    pub fn kind(&self) -> RecordKind {
        match self.body {
            RecordBody::Log { .. } => RecordKind::Log,
            RecordBody::Compaction { .. } => RecordKind::Compaction,
            RecordBody::Header(_) => RecordKind::Header,
            RecordBody::Checkpoint(_)
            | RecordBody::StructuredCheckpoint(_)
            | RecordBody::CheckpointHead(_) => RecordKind::Checkpoint,
            RecordBody::CheckpointPart(_) => RecordKind::CheckpointPart,
            RecordBody::StampedLog { .. } => RecordKind::StampedLog,
            RecordBody::Stable { .. } => RecordKind::Stable,
            #[cfg(feature = "unstable-history-archive")]
            RecordBody::Archive(_) => RecordKind::Archive,
            #[cfg(feature = "unstable-history-archive")]
            RecordBody::PurgePending(_) => RecordKind::PurgePending,
        }
    }
}

// --- CRC-32C (Castagnoli, reflected 0x82F63B78): the per-record checksum.
// Not a content hash: a purge rewrites it with the
// record.

#[allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]
const fn crc_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i: u32 = 0;
    while i < 256 {
        let mut c = i;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0x82F6_3B78
            } else {
                c >> 1
            };
            k += 1;
        }
        t[0][i as usize] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = t[k - 1][i];
            t[k][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            i += 1;
        }
        k += 1;
    }
    t
}

static CRC_TABLES: [[u32; 256]; 8] = crc_tables();

/// Table `k`'s entry for byte `b` (always in range: 8 tables of 256).
#[inline(always)]
fn crc_t(k: usize, b: u8) -> u32 {
    CRC_TABLES
        .get(k)
        .and_then(|t| t.get(usize::from(b)))
        .copied()
        .unwrap_or(0)
}

/// CRC-32C of `bytes`: a word (8 bytes) at a time, the rest a byte at a time.
pub fn crc32c(bytes: &[u8]) -> u32 {
    !crc32c_on(!0u32, bytes)
}

/// [`crc32c`]'s register carried over `bytes` (no pre- or post-inversion): `crc32c(a ++ b)` is
/// `!crc32c_on(crc32c_on(!0, a), b)`, so a long input can be checked a piece at a time.
pub(crate) fn crc32c_on(mut c: u32, bytes: &[u8]) -> u32 {
    let (words, rest) = bytes.as_chunks::<8>();
    let (t6, t7) = (6, 7);
    for w in words {
        let x = u64::from_le_bytes(*w) ^ u64::from(c);
        let b = x.to_le_bytes();
        c = crc_t(t7, b[0])
            ^ crc_t(t6, b[1])
            ^ crc_t(5, b[2])
            ^ crc_t(4, b[3])
            ^ crc_t(3, b[4])
            ^ crc_t(2, b[5])
            ^ crc_t(1, b[6])
            ^ crc_t(0, b[7]);
    }
    for &b in rest {
        c = crc_t(0, (c as u8) ^ b) ^ (c >> 8);
    }
    c
}

// --- decoding

fn read_record_body(
    r: &mut Reader<'_>,
    kind: u8,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<RecordBody, DecodeRefusal> {
    match kind {
        KIND_LOG => {
            let at = ApplyPos::new(r.js()?);
            let body = read_body(r, BodyKind::Record, &limits.record_limits(), budget)?;
            Ok(RecordBody::Log { at, body })
        }
        KIND_STAMPED_LOG => {
            let at = ApplyPos::new(r.js()?);
            let stable = RecordIndex(r.js()?);
            let body = read_body(r, BodyKind::Record, &limits.record_limits(), budget)?;
            Ok(RecordBody::StampedLog { at, stable, body })
        }
        KIND_STABLE => crate::codec::stable_record::read(r, budget)
            .map(|frontier| RecordBody::Stable { frontier }),
        KIND_HEADER => read_header(r, budget).map(RecordBody::Header),
        KIND_CHECKPOINT => {
            let (text, g) = crate::codec::checkpoint::read_checkpoint(r, limits, budget)?;
            let after = crate::codec::engine_internal::ckpt::read_after_text(r, limits, budget)?;
            // THE CHECKPOINT CANON, once the body is read: the verify walk and the
            // streaming readers call it at the same point
            let plain = after
                .is_none()
                .then(|| crate::codec::checkpoint::roots_text_bytes(&text.roots));
            crate::codec::checkpoint::canon(&g, plain)?;
            Ok(match after {
                None => RecordBody::Checkpoint(text),
                Some((roots, parts)) => RecordBody::StructuredCheckpoint(
                    crate::codec::engine_internal::ckpt::StructuredCheckpoint {
                        text,
                        roots,
                        parts,
                    },
                ),
            })
        }
        KIND_CHECKPOINT_PART => crate::codec::engine_internal::ckpt::read_part(r, limits, budget)
            .map(RecordBody::CheckpointPart),
        _ => {
            // KIND_COMPACTION: count ≥ 1, first index, then deltas ≥ 1
            let at = r.offset();
            let n = r.count(1, u64::MAX, "bytes_remaining")?;
            if n == 0 {
                return Err(DecodeRefusal::NonCanonical { at });
            }
            let mut out: Vec<RecordIndex> = budget.vec(n)?;
            let mut prev: Option<u64> = None;
            for _ in 0..n {
                let iat = r.offset();
                let v = match prev {
                    None => r.js()?,
                    Some(p) => {
                        let d = r.js_nonzero()?;
                        p.checked_add(d)
                            .filter(|&v| v <= crate::codec::id::MAX_JS_SAFE)
                            .ok_or(DecodeRefusal::IntOverJsSafe { at: iat })?
                    }
                };
                prev = Some(v);
                out.push(RecordIndex(v));
            }
            // the sealed form: n MACs, then the marker's own (left for `read_record`); told apart by
            // length alone
            let rem = r.remaining();
            if rem == 0 {
                return Ok(RecordBody::Compaction {
                    rewritten: out,
                    macs: None,
                });
            }
            let want = out
                .len()
                .checked_add(1)
                .and_then(|k| k.checked_mul(RECORD_MAC_BYTES));
            if want != Some(rem) {
                return Err(DecodeRefusal::NonCanonical { at: r.offset() });
            }
            let mut macs: Vec<[u8; RECORD_MAC_BYTES]> = budget.vec(out.len())?;
            for _ in 0..out.len() {
                let mat = r.offset();
                macs.push(
                    <[u8; RECORD_MAC_BYTES]>::try_from(r.bytes(RECORD_MAC_BYTES)?)
                        .map_err(|_| DecodeRefusal::Truncated { at: mat })?,
                );
            }
            Ok(RecordBody::Compaction {
                rewritten: out,
                macs: Some(macs),
            })
        }
    }
}

fn read_header(r: &mut Reader<'_>, budget: &mut Budget) -> Result<StoreHeader, DecodeRefusal> {
    let required = r.varint()?;
    let optional = r.varint()?;
    let kat = r.offset();
    let key_check =
        <[u8; 32]>::try_from(r.bytes(32)?).map_err(|_| DecodeRefusal::Truncated { at: kat })?;
    let sat = r.offset();
    let secret_check =
        <[u8; 32]>::try_from(r.bytes(32)?).map_err(|_| DecodeRefusal::Truncated { at: sat })?;
    let mut nonce = [0u8; 16];
    if required & FEATURE_REQUIRED_STAMPED_LOG != 0 {
        let nat = r.offset();
        nonce =
            <[u8; 16]>::try_from(r.bytes(16)?).map_err(|_| DecodeRefusal::Truncated { at: nat })?;
    }
    let n = r.count(MIN_EXT_BYTES, MAX_HEADER_EXTS as u64, "header_exts")?;
    let mut ext: Vec<HeaderExt> = budget.vec(n)?;
    for _ in 0..n {
        let tat = r.offset();
        let tag = r.js()?;
        if ext.last().is_some_and(|e| e.tag >= tag) {
            return Err(DecodeRefusal::NonCanonical { at: tat });
        }
        let lat = r.offset();
        let len = r.varint()?;
        if len == 0 {
            return Err(DecodeRefusal::NonCanonical { at: lat });
        }
        let len = usize::try_from(len)
            .ok()
            .filter(|&n| n <= MAX_HEADER_EXT_BYTES)
            .ok_or(DecodeRefusal::CountOverBound {
                bound: "header_ext_bytes",
            })?;
        if len > r.remaining() {
            return Err(DecodeRefusal::CountOverBound {
                bound: "bytes_remaining",
            });
        }
        let raw = r.bytes(len)?;
        budget.charge(len)?;
        ext.push(HeaderExt {
            tag,
            value: raw.to_vec(),
        });
    }
    Ok(StoreHeader {
        required,
        optional,
        key_check,
        secret_check,
        nonce,
        ext,
    })
}

/// A record's framing, read and checked (magic, format, engine, epoch, kind, length, the record
/// bound and the checksum): what every record decode does first. `body` reads the payload (for a
/// sealed kind, its MAC included).
#[derive(Debug)]
pub(crate) struct Frame<'a> {
    pub(crate) epoch: Epoch,
    pub(crate) kind: u8,
    pub(crate) body: Reader<'a>,
    pub(crate) body_start: usize,
    pub(crate) len: usize,
}

/// Read one record's framing at `r`'s position; `index` names it in a checksum refusal.
/// `crc_known`: the caller has already found `input`'s own trailing checksum
/// right ([`Record::checksum_ok`]); when this record is the whole input that is this record's
/// check, so it isn't computed twice. Anything else computes it.
pub(crate) fn read_frame<'a>(
    input: &'a [u8],
    r: &mut Reader<'a>,
    index: u64,
    limits: &Limits,
    crc_known: bool,
) -> Result<Frame<'a>, DecodeRefusal> {
    let start = r.offset();
    let magic =
        r.bytes(STORE_MAGIC.len())
            .map_err(|_| match short_magic(r.rest(), &STORE_MAGIC) {
                DecodeRefusal::Truncated { .. } => DecodeRefusal::Truncated { at: start },
                e => e,
            })?;
    if magic != STORE_MAGIC {
        return Err(DecodeRefusal::BadMagic);
    }
    let fat = r.offset();
    if r.u16_le()? != STORE_FORMAT {
        return Err(DecodeRefusal::UnknownField { at: fat });
    }
    let eat = r.offset();
    if r.bytes(ENGINE_NAME.len())? != ENGINE_NAME {
        // another engine's records: kessel-crdt reports MPCE-E564
        return Err(DecodeRefusal::UnknownField { at: eat });
    }
    let epoch = Epoch::new(r.js()?);
    let kat = r.offset();
    let kind = r.u8()?;
    if kind != KIND_LOG
        && kind != KIND_COMPACTION
        && kind != KIND_HEADER
        && kind != KIND_CHECKPOINT
        && kind != KIND_CHECKPOINT_PART
        && kind != KIND_STAMPED_LOG
        && kind != KIND_STABLE
    {
        #[cfg(feature = "unstable-history-archive")]
        if kind != KIND_ARCHIVE && kind != KIND_PURGE_PENDING {
            return Err(DecodeRefusal::UnknownField { at: kat });
        }
        #[cfg(not(feature = "unstable-history-archive"))]
        return Err(DecodeRefusal::UnknownField { at: kat });
    }
    let lat = r.offset();
    let len = r.varint()?;
    let len = usize::try_from(len).map_err(|_| DecodeRefusal::Truncated { at: lat })?;
    let body_start = r.offset();
    let total = body_start
        .saturating_sub(start)
        .saturating_add(len)
        .saturating_add(4);
    #[cfg(not(feature = "unstable-history-archive"))]
    if total > limits.record_bytes {
        return Err(DecodeRefusal::FrameTooLarge);
    }
    #[cfg(feature = "unstable-history-archive")]
    {
        // The default build's check above is the one it had before the archive, token for token;
        // an archive record's own limit is this build's alone.
        let most = if kind == KIND_ARCHIVE {
            limits.archive_record_bytes
        } else {
            limits.record_bytes
        };
        if total > most {
            return Err(DecodeRefusal::FrameTooLarge);
        }
    }
    if len.saturating_add(4) > r.remaining() {
        return Err(DecodeRefusal::Truncated { at: start });
    }
    let body = r.sub(len, true)?;
    let stored = r.u32_le()?;
    let end = body_start.saturating_add(len);
    let covered = input.get(start..end).unwrap_or(&[]);
    planted_check!(body.rest(), input.len(), limits);
    let whole = start == 0 && end.saturating_add(4) == input.len();
    if !(crc_known && whole) && crc32c(covered) != stored {
        return Err(DecodeRefusal::Checksum {
            record: RecordIndex(index),
        });
    }
    Ok(Frame {
        epoch,
        kind,
        body,
        body_start,
        len,
    })
}

/// A checkpoint's (or part's) payload split: a reader over the body its MAC covers, which reads to
/// its end. The MAC is the payload's last [`CHECKPOINT_MAC_BYTES`].
pub(crate) fn sealed_checkpoint<'a>(f: &mut Frame<'a>) -> Result<Reader<'a>, DecodeRefusal> {
    let inner = f
        .len
        .checked_sub(CHECKPOINT_MAC_BYTES)
        .ok_or(DecodeRefusal::Truncated { at: f.body_start })?;
    f.body.sub(inner, true)
}

/// Decode one record at `r`'s position; `index` names it in a checksum refusal.
fn read_record<'a>(
    input: &'a [u8],
    r: &mut Reader<'a>,
    index: u64,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<Record, DecodeRefusal> {
    let mut f = read_frame(input, r, index, limits, false)?;
    let (epoch, kind, len, body_start) = (f.epoch, f.kind, f.len, f.body_start);
    #[cfg(feature = "unstable-history-archive")]
    if kind == KIND_ARCHIVE {
        return archive_record(f, limits, budget);
    }
    #[cfg(feature = "unstable-history-archive")]
    if kind == KIND_PURGE_PENDING {
        return purge_pending_record(f, limits, budget);
    }
    let mut mac = [0u8; CHECKPOINT_MAC_BYTES];
    let rb = if kind == KIND_CHECKPOINT || kind == KIND_CHECKPOINT_PART {
        // the MAC is the payload's end: the body is what comes before it (a body reads to its end)
        let mut sealed = sealed_checkpoint(&mut f)?;
        let rb = read_record_body(&mut sealed, kind, limits, budget)?;
        sealed.finish()?;
        mac.copy_from_slice(f.body.bytes(CHECKPOINT_MAC_BYTES)?);
        rb
    } else if kind == KIND_STAMPED_LOG || kind == KIND_STABLE {
        // the chained MAC is the payload's end, as a checkpoint's
        let inner = len
            .checked_sub(RECORD_MAC_BYTES)
            .ok_or(DecodeRefusal::Truncated { at: body_start })?;
        let mut sealed = f.body.sub(inner, true)?;
        let rb = read_record_body(&mut sealed, kind, limits, budget)?;
        sealed.finish()?;
        let m = f.body.bytes(RECORD_MAC_BYTES)?;
        mac.get_mut(..RECORD_MAC_BYTES)
            .ok_or(DecodeRefusal::Truncated { at: body_start })?
            .copy_from_slice(m);
        rb
    } else {
        let rb = read_record_body(&mut f.body, kind, limits, budget)?;
        if let RecordBody::Compaction { macs: Some(_), .. } = rb {
            // a sealed marker's own chained MAC: the payload's last bytes
            let m = f.body.bytes(RECORD_MAC_BYTES)?;
            mac.get_mut(..RECORD_MAC_BYTES)
                .ok_or(DecodeRefusal::Truncated { at: body_start })?
                .copy_from_slice(m);
        }
        rb
    };
    f.body.finish()?;
    Ok(Record {
        header: RecordHeader {
            magic: STORE_MAGIC,
            format: STORE_FORMAT,
            engine: ENGINE_NAME,
            epoch,
        },
        body: rb,
        mac,
    })
}

/// An archive record from its checked frame: its body, then its 16-byte MAC.
#[cfg(feature = "unstable-history-archive")]
fn archive_record(
    mut f: Frame<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<Record, DecodeRefusal> {
    let inner = f
        .len
        .checked_sub(RECORD_MAC_BYTES)
        .ok_or(DecodeRefusal::Truncated { at: f.body_start })?;
    let mut sealed = f.body.sub(inner, true)?;
    let body = crate::codec::archive_record::read(&mut sealed, limits, budget)?;
    sealed.finish()?;
    let m = f.body.bytes(RECORD_MAC_BYTES)?;
    f.body.finish()?;
    let mut rec = Record::new(f.epoch, RecordBody::Archive(body));
    for (o, b) in rec.mac.iter_mut().zip(m) {
        *o = *b;
    }
    Ok(rec)
}

/// A purge in progress from its checked frame: its body, then its chained 16-byte MAC, as a
/// stamped log record's.
#[cfg(feature = "unstable-history-archive")]
fn purge_pending_record(
    mut f: Frame<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<Record, DecodeRefusal> {
    let inner = f
        .len
        .checked_sub(RECORD_MAC_BYTES)
        .ok_or(DecodeRefusal::Truncated { at: f.body_start })?;
    let mut sealed = f.body.sub(inner, true)?;
    let body = crate::codec::purge_pending::read(&mut sealed, limits, budget)?;
    sealed.finish()?;
    let m = f.body.bytes(RECORD_MAC_BYTES)?;
    f.body.finish()?;
    let mut rec = Record::new(f.epoch, RecordBody::PurgePending(body));
    for (o, b) in rec.mac.iter_mut().zip(m) {
        *o = *b;
    }
    Ok(rec)
}

/// The most records the record list's first growth makes room for ([`grow_records`]).
pub(crate) const FIRST_RECORDS: usize = 4;

/// The record list's next capacity when it is full (`len` records, `cap` room), charged in full to
/// `budget` before the caller reserves it: it grows geometrically, never past one record per
/// [`MIN_RECORD_BYTES`] of input. The streaming checkpoint reader charges the first growth alike.
pub(crate) fn grow_records(
    len: usize,
    cap: usize,
    input_len: usize,
    budget: &mut Budget,
) -> Result<usize, DecodeRefusal> {
    let cap = cap.saturating_mul(2).max(FIRST_RECORDS).min(
        input_len
            .checked_div(MIN_RECORD_BYTES)
            .unwrap_or(0)
            .saturating_add(1),
    );
    let bytes = cap
        .checked_mul(std::mem::size_of::<Record>())
        .ok_or(DecodeRefusal::Amplification)?;
    if cap <= len {
        return Err(DecodeRefusal::Amplification);
    }
    budget.charge(bytes)?;
    Ok(cap)
}

/// Decode a concatenation of records (zero or more).
pub(crate) fn decode_records(input: &[u8], limits: &Limits) -> Result<Vec<Record>, DecodeRefusal> {
    let mut budget = Budget::for_input(input.len(), limits);
    let mut r = Reader::new(input, 0);
    let mut out: Vec<Record> = Vec::new();
    let mut index: u64 = 0;
    while r.remaining() > 0 {
        if out.len() == out.capacity() {
            let cap = grow_records(out.len(), out.capacity(), input.len(), &mut budget)?;
            out.reserve_exact(cap.saturating_sub(out.len()));
        }
        let rec = read_record(input, &mut r, index, limits, &mut budget)?;
        out.push(rec);
        index = index.saturating_add(1);
    }
    Ok(out)
}

// --- framing

/// Split a concatenation of records (an append-only file) into one byte range per record,
/// for a host whose store keeps records in one file rather than one row each (interface
/// r1.5). It reads only each record's framing (magic, format, engine, epoch, kind and length,
/// to find where the record ends) and **decodes nothing**: every range still goes through
/// [`crate::codec::Door::decode_records`] when the store is loaded, and that is where a bad record is
/// refused. Bytes it can't frame (a bad magic, a cut header, a length past the end) become the
/// last range as they are, so a torn tail stays a torn last record (`MPCE-E562` on load).
/// Allocates at most one range per 19 input bytes.
pub fn split_records(input: crate::codec::Untrusted<'_>) -> Vec<std::ops::Range<usize>> {
    let input = input.0;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let end = input
            .get(pos..)
            .and_then(frame_len)
            .and_then(|n| pos.checked_add(n));
        match end {
            Some(end) if end <= input.len() && end > pos => {
                out.push(pos..end);
                pos = end;
            }
            _ => {
                out.push(pos..input.len());
                break;
            }
        }
    }
    out
}

/// The total length of the record framed at the start of `b` (header through checksum), or
/// `None` if its framing can't be read.
fn frame_len(b: &[u8]) -> Option<usize> {
    let mut r = Reader::new(b, 0);
    if r.bytes(STORE_MAGIC.len()).ok()? != STORE_MAGIC {
        return None;
    }
    r.u16_le().ok()?;
    r.bytes(ENGINE_NAME.len()).ok()?;
    r.varint().ok()?;
    r.u8().ok()?;
    let len = usize::try_from(r.varint().ok()?).ok()?;
    r.offset().checked_add(len)?.checked_add(4)
}

// --- encoding

pub(crate) fn write_record(rec: &Record) -> Vec<u8> {
    write_record_at(rec, own_graph_version(&rec.body))
}

/// The graph section version a record's body holds: its checkpoint's
/// ([`crate::codec::Checkpoint::graph_version`], a head's or record 1's); `V2` for a body with no graph
/// section (written the same at any version).
pub(crate) fn own_graph_version(body: &RecordBody) -> crate::codec::checkpoint::GraphVersion {
    match body {
        RecordBody::Checkpoint(c) => c.graph_version,
        RecordBody::CheckpointHead(h) => h.graph.version,
        RecordBody::StructuredCheckpoint(c) => c.text.graph_version,
        _ => crate::codec::checkpoint::GraphVersion::V2,
    }
}

/// Sets the graph section version a record's body holds (a body with no graph section: none).
pub(crate) fn set_graph_version(body: &mut RecordBody, v: crate::codec::checkpoint::GraphVersion) {
    match body {
        RecordBody::Checkpoint(c) => c.graph_version = v,
        RecordBody::CheckpointHead(h) => h.graph.version = v,
        RecordBody::StructuredCheckpoint(c) => c.text.graph_version = v,
        _ => {}
    }
}

/// [`write_record`] with a checkpoint's graph section at version `v` (any other kind of record is
/// the same bytes at either version).
pub(crate) fn write_record_at(rec: &Record, v: crate::codec::checkpoint::GraphVersion) -> Vec<u8> {
    let mut b = Writer::default();
    let kind = match &rec.body {
        RecordBody::Log { at, body } => {
            b.varint(at.get());
            write_body(&mut b, body, BodyKind::Record);
            KIND_LOG
        }
        RecordBody::Compaction { rewritten, macs } => {
            b.varint(rewritten.len() as u64);
            let mut prev: Option<u64> = None;
            for ix in rewritten {
                b.varint(prev.map_or(ix.0, |p| ix.0.saturating_sub(p)));
                prev = Some(ix.0);
            }
            if let Some(m) = macs {
                for x in m {
                    b.bytes(x);
                }
                b.bytes(
                    rec.mac
                        .get(..RECORD_MAC_BYTES)
                        .unwrap_or(&[0; RECORD_MAC_BYTES]),
                );
            }
            KIND_COMPACTION
        }
        RecordBody::Header(h) => {
            b.varint(h.required);
            b.varint(h.optional);
            b.bytes(&h.key_check);
            b.bytes(&h.secret_check);
            if h.required & FEATURE_REQUIRED_STAMPED_LOG != 0 {
                b.bytes(&h.nonce);
            }
            b.varint(h.ext.len() as u64);
            for e in &h.ext {
                b.varint(e.tag);
                b.lp(&e.value);
            }
            KIND_HEADER
        }
        RecordBody::Checkpoint(c) => {
            crate::codec::checkpoint::write_checkpoint_at(&mut b, c, v);
            b.bytes(&rec.mac);
            KIND_CHECKPOINT
        }
        RecordBody::CheckpointHead(h) => {
            crate::codec::checkpoint::write_checkpoint_at(&mut b, &h.with_no_runs(), v);
            b.bytes(&rec.mac);
            KIND_CHECKPOINT
        }
        RecordBody::StructuredCheckpoint(c) => {
            crate::codec::engine_internal::ckpt::write_structured_at(&mut b, c, v);
            b.bytes(&rec.mac);
            KIND_CHECKPOINT
        }
        RecordBody::CheckpointPart(p) => {
            crate::codec::engine_internal::ckpt::write_part(&mut b, p);
            b.bytes(&rec.mac);
            KIND_CHECKPOINT_PART
        }
        RecordBody::StampedLog { at, stable, body } => {
            b.varint(at.get());
            b.varint(stable.0);
            write_body(&mut b, body, BodyKind::Record);
            b.bytes(
                rec.mac
                    .get(..RECORD_MAC_BYTES)
                    .unwrap_or(&[0; RECORD_MAC_BYTES]),
            );
            KIND_STAMPED_LOG
        }
        RecordBody::Stable { frontier } => {
            crate::codec::stable_record::write(&mut b, frontier);
            b.bytes(
                rec.mac
                    .get(..RECORD_MAC_BYTES)
                    .unwrap_or(&[0; RECORD_MAC_BYTES]),
            );
            KIND_STABLE
        }
        #[cfg(feature = "unstable-history-archive")]
        RecordBody::Archive(a) => {
            let mut mac = [0; RECORD_MAC_BYTES];
            for (o, b) in mac.iter_mut().zip(&rec.mac) {
                *o = *b;
            }
            crate::codec::archive_record::write(&mut b, a, &mac);
            KIND_ARCHIVE
        }
        #[cfg(feature = "unstable-history-archive")]
        RecordBody::PurgePending(p) => {
            crate::codec::purge_pending::write(&mut b, p);
            b.bytes(
                rec.mac
                    .get(..RECORD_MAC_BYTES)
                    .unwrap_or(&[0; RECORD_MAC_BYTES]),
            );
            KIND_PURGE_PENDING
        }
    };
    let mut w = Writer::default();
    w.bytes(&rec.header.magic);
    w.bytes(&rec.header.format.to_le_bytes());
    w.bytes(&rec.header.engine);
    w.varint(rec.header.epoch.get());
    w.u8(kind);
    w.lp(&b.out);
    let c = crc32c(&w.out);
    w.bytes(&c.to_le_bytes());
    w.out
}
