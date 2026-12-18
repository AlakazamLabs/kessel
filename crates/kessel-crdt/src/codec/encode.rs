//! The canonical encoders. Each writes the one canonical encoding of its input and then
//! decodes what it wrote under `limits`, so **the encoder never emits bytes the decoder
//! refuses**: an input that isn't canonical (unsorted roots or runs, mergeable segments,
//! an empty piece, a count over a bound, an integer over 2^53 − 1, ...) is refused with the
//! refusal the decoder gives its bytes (or `NonCanonical { at: 0 }` if they decode to
//! something else). Every output is a fresh buffer.

use crate::codec::body::{write_body, Body, BodyKind, SEC_META};
use crate::codec::cursor::Writer;
use crate::codec::id::{
    AgentId, ApplyPos, Epoch, LimitsHint, Version, VersionVector, VvPart, MAX_JS_SAFE,
};
use crate::codec::record::{self, Record, RecordBody};
use crate::codec::{frame, Canonical, DecodeRefusal, Limits};

fn checked<T: PartialEq>(
    bytes: Vec<u8>,
    want: &T,
    back: Result<T, DecodeRefusal>,
) -> Result<Canonical, DecodeRefusal> {
    match back {
        Ok(v) if &v == want => Ok(Canonical::new(bytes)),
        Ok(_) => Err(DecodeRefusal::NonCanonical { at: 0 }),
        Err(e) => Err(e),
    }
}

/// An update (wire frame kind 1) carrying `body`. An update has no meta section (group tokens and
/// host tags never cross the wire), so a body with any run's `meta` set is refused
/// (`UnknownField { at: 0 }`): strip it first.
pub fn update(body: &Body, limits: &Limits) -> Result<Canonical, DecodeRefusal> {
    if body
        .runs
        .iter()
        .any(|r| r.meta != crate::codec::body::RunMeta::default())
    {
        return Err(DecodeRefusal::UnknownField { at: 0 });
    }
    let b = frame::write_update(body);
    let back = frame::decode_update(&b, limits);
    checked(b, body, back)
}

/// The bytes [`update`] gives for `body`, written without decoding them back. For a body
/// [`update`] accepts (canonical, no run `meta`) they are exactly its output; for any other body
/// they are not canonical, and nothing here says so. For a caller that hashes the encoding of a
/// body it already holds as decoded and checked (a run's content-digest payload), never for bytes
/// that leave the process.
#[doc(hidden)]
pub fn update_unchecked(body: &Body) -> Vec<u8> {
    frame::write_update(body)
}

/// Buffers for [`update_unchecked_into`], kept across calls.
#[doc(hidden)]
#[derive(Default)]
pub struct UpdateBuffers {
    s: crate::codec::cursor::Writer,
    c: crate::codec::cursor::Writer,
    w: crate::codec::cursor::Writer,
    f: crate::codec::cursor::Writer,
}

/// [`update_unchecked`]'s bytes, into `b`: no allocation once its buffers have grown.
#[doc(hidden)]
pub fn update_unchecked_into<'a>(body: &Body, b: &'a mut UpdateBuffers) -> &'a [u8] {
    crate::codec::body::write_update_sections(&mut b.s, &mut b.c, &mut b.w, body);
    b.f.out.clear();
    frame::write_frame_into(&mut b.f, crate::codec::frame::Kind::Update, &b.w.out);
    &b.f.out
}

/// A version vector (wire frame kind 2), the single form: refused (`FrameTooLarge`) when it is over
/// [`Limits::vv_part_limit`]; [`vv_parts`] cuts a vector of any size.
pub fn version_vector(v: &VersionVector, limits: &Limits) -> Result<Canonical, DecodeRefusal> {
    let b = frame::write_version_vector(v);
    let back = frame::decode_version_vector(&b, limits);
    checked(b, v, back)
}

/// One version-vector part (wire frame kind 4, "vv range"), within [`Limits::vv_part_limit`].
pub fn vv_part(p: &VvPart, limits: &Limits) -> Result<Canonical, DecodeRefusal> {
    let b = frame::write_vv_part(p);
    let back = frame::decode_vv_part(&b, limits);
    checked(b, p, back)
}

/// `v` as consecutive version-vector parts (wire frame kind 4) covering the whole agent ID space
/// from agent 1, in order, each carrying `hint` and each at most [`Limits::vv_part_limit`] bytes: a
/// greedy cut in agent order (each part from its first entry's agent, the first from agent 1,
/// the last open-ended). An empty vector is one part with no entries. Refused
/// (`FrameTooLarge`) only if one entry alone can't fit a part (limits far below the floor).
pub fn vv_parts(
    v: &VersionVector,
    hint: Option<LimitsHint>,
    limits: &Limits,
) -> Result<Vec<Canonical>, DecodeRefusal> {
    let cap = limits.vv_part_limit();
    let mut head = Writer::default();
    frame::write_vv_part_head(&mut head, MAX_JS_SAFE, MAX_JS_SAFE, hint);
    let head = head.out.len();
    // a frame's bytes for a payload whose entries take `body` bytes (n of them), with the
    // longest lo and hi: never under the part's real size
    let frame = |n: usize, body: usize| {
        let payload = head.saturating_add(vlen(n as u64)).saturating_add(body);
        6usize
            .saturating_add(vlen(payload as u64))
            .saturating_add(payload)
    };
    let es = v.as_slice();
    // the cut, as the index each part starts at
    let mut starts: Vec<usize> = vec![0];
    let (mut n, mut body, mut prev) = (0usize, 0usize, 0u64);
    for (i, (a, q)) in es.iter().enumerate() {
        let eb = vlen(a.get().saturating_sub(prev)).saturating_add(vlen(q.get()));
        if frame(n.saturating_add(1), body.saturating_add(eb)) <= cap {
            (n, body, prev) = (n.saturating_add(1), body.saturating_add(eb), a.get());
            continue;
        }
        if n == 0 {
            return Err(DecodeRefusal::FrameTooLarge);
        }
        // a new part from this entry's agent: its delta is 1
        let eb = vlen(1).saturating_add(vlen(q.get()));
        if frame(1, eb) > cap {
            return Err(DecodeRefusal::FrameTooLarge);
        }
        starts.push(i);
        (n, body, prev) = (1, eb, a.get());
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &from) in starts.iter().enumerate() {
        let to = starts.get(k.saturating_add(1)).copied();
        let lo = if k == 0 {
            AgentId::new(1)
        } else {
            es.get(from).map(|e| e.0)
        };
        let hi = match to {
            Some(t) => Some(
                es.get(t)
                    .map(|e| e.0)
                    .ok_or(DecodeRefusal::NonCanonical { at: 0 })?,
            ),
            None => None,
        };
        let entries = es
            .get(from..to.unwrap_or(es.len()))
            .ok_or(DecodeRefusal::NonCanonical { at: 0 })?
            .to_vec();
        let entries =
            VersionVector::from_sorted(entries).ok_or(DecodeRefusal::NonCanonical { at: 0 })?;
        let lo = lo.ok_or(DecodeRefusal::NonCanonical { at: 0 })?;
        let p = VvPart::new(lo, hi, entries, hint).ok_or(DecodeRefusal::NonCanonical { at: 0 })?;
        out.push(vv_part(&p, limits)?);
    }
    Ok(out)
}

/// A length-prefixed string's length in bytes, for `n` bytes.
pub(crate) fn lp_len(n: usize) -> usize {
    vlen(n as u64).saturating_add(n)
}

/// A varint's length in bytes.
pub(crate) fn vlen(mut v: u64) -> usize {
    let mut n = 1usize;
    while v >= 0x80 {
        v >>= 7;
        n = n.saturating_add(1);
    }
    n
}

/// A version (wire frame kind 3).
pub fn version(v: &Version, limits: &Limits) -> Result<Canonical, DecodeRefusal> {
    let b = frame::write_version(v);
    let back = frame::decode_version(&b, limits);
    checked(b, v, back)
}

/// One store record: a checkpoint's graph section at the version it holds
/// ([`crate::codec::Checkpoint::graph_version`]), held there to that version's canon by the
/// decode-back.
pub fn record(r: &Record, limits: &Limits) -> Result<Canonical, DecodeRefusal> {
    record_at(r, limits, record::own_graph_version(&r.body))
}

/// [`record`] with a checkpoint's graph section at version `v` (`engine_internal::ckpt::record_at`):
/// `r`'s content at `v` (a rewrite at the version found), so the record decoded back holds `v`,
/// and is compared with `r` as holding `r`'s own version; every other field is compared as is.
pub(crate) fn record_at(
    r: &Record,
    limits: &Limits,
    v: crate::codec::checkpoint::GraphVersion,
) -> Result<Canonical, DecodeRefusal> {
    let b = record::write_record_at(r, v);
    let own = record::own_graph_version(&r.body);
    let back = record::decode_records(&b, limits).map(|mut v| match (v.pop(), v.is_empty()) {
        (Some(one), true) => Ok(one),
        _ => Err(DecodeRefusal::NonCanonical { at: 0 }),
    });
    let back = back.and_then(|x| x).map(|mut one| {
        if record::own_graph_version(&one.body) == v {
            record::set_graph_version(&mut one.body, own);
        }
        one
    });
    checked(b, r, back)
}

/// A digest of every field of a checkpoint record's body (`None`: another kind of record).
///
/// **Its only role**: [`checkpoint_record_sized`] compares it, on bytes that call
/// just built, in place of holding a second whole copy. It is never stored, never sent, never read
/// from anything else and never exposed, and it says nothing about a record from anywhere else.
/// Every type under the body derives `Hash`: `digest_tests` flips each field and refuses a
/// hand-written impl, and test builds compare with `PartialEq` as well and fail if they disagree.
fn checkpoint_digest(body: &crate::codec::RecordBody) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    match body {
        crate::codec::RecordBody::Checkpoint(c) => (0u8, c).hash(&mut h),
        crate::codec::RecordBody::StructuredCheckpoint(c) => (1u8, c).hash(&mut h),
        crate::codec::RecordBody::CheckpointPart(c) => (2u8, c).hash(&mut h),
        _ => return None,
    }
    Some(h.finish())
}

/// A checkpoint record's encoding, as [`record`] gives, holding one whole copy at a time (a cut's
/// peak follows its runs: `CheckpointRun` is 136 B in memory and a few on disk). What [`record`]
/// compares field by field is compared here by a digest of every field (derived `Hash`, SipHash
/// with fixed keys: it stands against a bug in writing or reading a record, not an adversary, who
/// doesn't choose the engine's own state and gains nothing from a collision): the digest is taken,
/// `r` dropped, and only then is the record decoded back. Any other kind goes to [`record`].
pub(crate) fn checkpoint_record_sized(
    r: Record,
    limits: &Limits,
    v: crate::codec::checkpoint::GraphVersion,
) -> Result<Canonical, SizedRefusal> {
    let Some(want) = checkpoint_digest(&r.body) else {
        let written = |e| (e, record::write_record_at(&r, v).len());
        return record_at(&r, limits, v).map_err(written);
    };
    let (header, mac) = (r.header, r.mac);
    let mut b = record::write_record_at(&r, v);
    b.shrink_to_fit();
    drop(r);
    let n = b.len();
    let mut back = record::decode_records(&b, limits).map_err(|e| (e, n))?;
    match (back.pop(), back.is_empty()) {
        (Some(one), true) => {
            let same = one.header == header
                && one.mac == mac
                && checkpoint_digest(&one.body) == Some(want);
            if same {
                Ok(Canonical::new(b))
            } else {
                Err((DecodeRefusal::NonCanonical { at: 0 }, n))
            }
        }
        _ => Err((DecodeRefusal::NonCanonical { at: 0 }, n)),
    }
}

/// A refusal and the bytes of the record it was about.
#[doc(hidden)]
pub type SizedRefusal = (DecodeRefusal, usize);

/// The bytes [`record`] writes for `r`, without the decode-back: for a writer naming the size of a
/// record it was refused, never for bytes that leave the process.
#[doc(hidden)]
pub fn record_bytes_unchecked(r: &Record) -> usize {
    record::write_record(r).len()
}

const KIND_LOG: u8 = 0x01;
/// A stamped log record's kind byte (stamped-log stores, required bit 3).
const KIND_STAMPED_LOG: u8 = 0x06;

/// Where the body given to the paired encoder came from.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyOrigin {
    /// Built here (an edit), or an update's body with anything changed: its update is decoded
    /// back in full in every build, which is also what checks it against the decode limits.
    Built,
    /// Exactly the body an accepted update of `wire_bytes` bytes decoded to: every run of it, its
    /// own root table. That update already passed the decoder under these limits, and
    /// `encode(decode(b)) == b` (`roundtrip_tests`, `engine_roundtrip_tests`, the fuzz targets), so
    /// the update written here is those same bytes and decoding it back can't say anything new.
    /// Release builds skip the decode-back (unless the length differs: then it runs, as for
    /// `Built`); test and debug builds keep it and assert the two equal. `kessel-crdt`'s
    /// `store::AsDecoded` is the only maker. A caller with a body from anywhere else must say
    /// `Built`.
    AsDecoded { wire_bytes: u64 },
}

/// Both encodings of one applied change, byte for byte what [`update`] gives for `body` and
/// what [`record`] gives for `Record::new(epoch, RecordBody::Log { at, body })`, with the
/// sections they share (structure and content) written once.
///
/// **The checks.** The update is decoded back in full and compared (as [`update`] does) when
/// `body` is [`BodyOrigin::Built`]; [`BodyOrigin`] says when it isn't and what stands in its place.
/// The update is what peers decode, under the tighter allocation budget (`Budget::for_input` of its
/// own, shorter length). The record's own parts are checked by structure, not decoded again: its
/// frame fields (magic, format, engine, epoch, the log kind), its length against `record_bytes`,
/// its position and its meta section (one zero flag byte per run). Its structure and
/// content sections are the update's, and a record decode of them
/// would pass too: its budget is `for_input` of the longer record (it only grows with the input
/// length), and a zero meta flag charges nothing (`read_meta` charges only tag bytes), so the
/// record's charges equal the update's. Every load decodes the record in full anyway. Like
/// [`update`], a body with any run's `meta` set is refused (`UnknownField { at: 0 }`).
#[doc(hidden)]
pub fn update_and_log_record(
    body: &Body,
    at: ApplyPos,
    epoch: Epoch,
    limits: &Limits,
) -> Result<(Canonical, Canonical), DecodeRefusal> {
    update_and_log_record_from(body, at, epoch, limits, BodyOrigin::Built)
}

/// [`update_and_log_record`] for a body of the given [`BodyOrigin`].
#[doc(hidden)]
pub fn update_and_log_record_from(
    body: &Body,
    at: ApplyPos,
    epoch: Epoch,
    limits: &Limits,
    origin: BodyOrigin,
) -> Result<(Canonical, Canonical), DecodeRefusal> {
    paired(
        body,
        at,
        None,
        epoch,
        limits,
        PairedAs {
            origin,
            crc_at: Crc::Now,
            drop_meta: false,
        },
    )
}

/// [`update_and_log_record`] for a stamped-log store (required bit 3): the record is a stamped log
/// record (kind `0x06`) naming its S record `stable`, with its chained MAC all zero (the store
/// seals it: [`Record::seal_record_encoded`]); byte for byte what [`record`] gives for
/// `Record::new(epoch, RecordBody::StampedLog { at, stable, body })`.
#[doc(hidden)]
pub fn update_and_stamped_log_record(
    body: &Body,
    at: ApplyPos,
    stable: crate::codec::format::RecordIndex,
    epoch: Epoch,
    limits: &Limits,
) -> Result<(Canonical, Canonical), DecodeRefusal> {
    paired(
        body,
        at,
        Some(stable),
        epoch,
        limits,
        PairedAs {
            origin: BodyOrigin::Built,
            crc_at: Crc::Now,
            drop_meta: false,
        },
    )
}

/// [`update_and_stamped_log_record`] for the store's seal, which writes the checksum over the MAC
/// (one checksum pass): the record's checksum is left zero, so it is valid only once it has
/// been through [`Record::seal_record_encoded`]. Hand it to nothing else.
#[doc(hidden)]
pub fn update_and_open_stamped_log_record(
    body: &Body,
    at: ApplyPos,
    stable: crate::codec::format::RecordIndex,
    epoch: Epoch,
    limits: &Limits,
    origin: BodyOrigin,
) -> Result<(Canonical, Canonical), DecodeRefusal> {
    paired(
        body,
        at,
        Some(stable),
        epoch,
        limits,
        PairedAs {
            origin,
            crc_at: Crc::AtSeal,
            drop_meta: false,
        },
    )
}

/// The record alone, for a change nobody is sent: byte for byte the record
/// [`update_and_log_record`] gives (`stable`: [`update_and_open_stamped_log_record`]'s, its checksum
/// the seal's), with no update written. Its sections are read back against `body` as a built
/// update's are, by the streaming verify only: `Err` for a body it doesn't take (a run's `meta`,
/// provenance, a structured segment), and the caller encodes the record in full ([`record`]).
#[doc(hidden)]
pub fn log_record_alone(
    body: &Body,
    at: ApplyPos,
    stable: Option<crate::codec::format::RecordIndex>,
    epoch: Epoch,
    limits: &Limits,
) -> Result<Canonical, DecodeRefusal> {
    let no_meta = crate::codec::body::RunMeta::default();
    if body.runs.iter().any(|r| r.meta != no_meta) {
        return Err(DecodeRefusal::UnknownField { at: 0 });
    }
    let mut sections = Writer::with_capacity(PAIRED_SECTIONS);
    write_body(&mut sections, body, BodyKind::Update);
    let secs = sections.out;
    if !frame::walk_sections(&secs, body, limits) {
        return Err(DecodeRefusal::NonCanonical { at: 0 });
    }
    let crc_at = match stable {
        Some(_) => Crc::AtSeal,
        None => Crc::Now,
    };
    let runs = body.runs.len();
    let part = Writer::with_capacity(runs.saturating_add(PAIRED_FRAMING));
    let how = RecordAs {
        stamp: stable,
        crc_at,
        drop_meta: false,
    };
    record_of(&secs, runs, at, epoch, limits, how, part).map(Canonical::new)
}

/// How one paired encoding goes.
struct PairedAs {
    origin: BodyOrigin,
    crc_at: Crc,
    /// Planted (a row's own): the record without its meta section.
    drop_meta: bool,
}

/// Whether the paired encoder writes the record's checksum.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Crc {
    /// Here, over what it wrote.
    Now,
    /// The store's seal writes it over the MAC: zero until then.
    AtSeal,
}

/// The paired encoder's first guess at its sections' size (one allocation for a typical update;
/// a larger one grows).
const PAIRED_SECTIONS: usize = 256;

/// Room for a frame's or a record's own bytes around what it holds (magic, version, kind, length
/// prefix; the record header, epoch, position, S, meta flag, MAC and CRC).
const PAIRED_FRAMING: usize = 96;

fn paired(
    body: &Body,
    at: ApplyPos,
    stamp: Option<crate::codec::format::RecordIndex>,
    epoch: Epoch,
    limits: &Limits,
    how: PairedAs,
) -> Result<(Canonical, Canonical), DecodeRefusal> {
    let PairedAs {
        origin,
        crc_at,
        drop_meta,
    } = how;
    if body
        .runs
        .iter()
        .any(|r| r.meta != crate::codec::body::RunMeta::default())
    {
        return Err(DecodeRefusal::UnknownField { at: 0 });
    }
    // the shared sections: structure and content
    let mut sections = Writer::with_capacity(PAIRED_SECTIONS);
    write_body(&mut sections, body, BodyKind::Update);
    let sec_len = sections.out.len();
    let mut upd = Writer::with_capacity(sec_len.saturating_add(PAIRED_FRAMING));
    frame::write_frame_into(&mut upd, frame::Kind::Update, &sections.out);
    drop(sections);
    let upd = upd.out;
    // where the sections lie in it: after the frame's own bytes, checked against them written
    // again for that length (so what follows is exactly the sections)
    let hdr = upd.len().saturating_sub(sec_len);
    let mut part = Writer::with_capacity(body.runs.len().saturating_add(PAIRED_FRAMING));
    frame::write_frame_header(&mut part, frame::Kind::Update, sec_len);
    if upd.get(..hdr) != Some(&part.out[..]) {
        return Err(DecodeRefusal::NonCanonical { at: 0 });
    }
    let secs = upd.get(hdr..).unwrap_or_default();
    decode_back(&upd, body, limits, origin)?;
    let how = RecordAs {
        stamp,
        crc_at,
        drop_meta,
    };
    let rec = record_of(secs, body.runs.len(), at, epoch, limits, how, part)?;
    Ok((Canonical::new(upd), Canonical::new(rec)))
}

/// How [`record_of`] writes a record.
struct RecordAs {
    /// A stamped log record naming this S record.
    stamp: Option<crate::codec::format::RecordIndex>,
    crc_at: Crc,
    drop_meta: bool,
}

/// The log record holding `secs`, an update's sections of `runs` runs without meta, checked by
/// structure. `part`: a scratch writer.
fn record_of(
    secs: &[u8],
    runs: usize,
    at: ApplyPos,
    epoch: Epoch,
    limits: &Limits,
    how: RecordAs,
    mut part: Writer,
) -> Result<Vec<u8>, DecodeRefusal> {
    let RecordAs {
        stamp,
        crc_at,
        drop_meta,
    } = how;
    let sec_len = secs.len();
    // the record: its position, the sections, and a meta section of one zero flag per run, written
    // straight into it (its payload's length is the sum of its parts' lengths, checked below)
    let kind = if stamp.is_some() {
        KIND_STAMPED_LOG
    } else {
        KIND_LOG
    };
    let s_len = stamp.map_or(0, |st| vlen(st.0));
    let pos_len = vlen(at.get()).saturating_add(s_len);
    let meta_len = if drop_meta {
        0
    } else {
        vlen(runs as u64).saturating_add(runs).saturating_add(1)
    };
    let mac_len = if stamp.is_some() {
        record::RECORD_MAC_BYTES
    } else {
        0
    };
    let payload_len = pos_len
        .saturating_add(sec_len)
        .saturating_add(meta_len)
        .saturating_add(mac_len);
    let header = Record::new(
        epoch,
        RecordBody::Log {
            at,
            body: Body::default(),
        },
    )
    .header;
    let mut rec = Writer::with_capacity(payload_len.saturating_add(PAIRED_FRAMING));
    rec.bytes(&header.magic);
    rec.bytes(&header.format.to_le_bytes());
    rec.bytes(&header.engine);
    rec.varint(epoch.get());
    rec.u8(kind);
    let frame_len = rec.out.len();
    rec.varint(payload_len as u64);
    let payload_at = rec.out.len();
    rec.varint(at.get());
    if let Some(st) = stamp {
        rec.varint(st.0);
    }
    rec.bytes(secs);
    if !drop_meta {
        rec.u8(SEC_META);
        rec.lp_zeros(runs);
    }
    if stamp.is_some() {
        rec.bytes(&[0u8; record::RECORD_MAC_BYTES]);
    }
    let covered = rec.out.len();
    let crc = match crc_at {
        Crc::Now => record::crc32c(&rec.out),
        Crc::AtSeal => 0,
    };
    rec.bytes(&crc.to_le_bytes());
    // the record's own parts, by structure, each written into the scratch writer in turn and
    // compared where it lies in the payload as written
    let payload = rec.out.get(payload_at..covered).unwrap_or_default();
    // its tail: the meta section and the MAC's place
    part.out.clear();
    part.u8(SEC_META);
    part.lp_zeros(runs);
    if stamp.is_some() {
        part.bytes(&[0u8; record::RECORD_MAC_BYTES]);
    }
    let tail_len = part.out.len();
    let tail_ok = payload.ends_with(&part.out);
    // its position (and S)
    part.out.clear();
    part.varint(at.get());
    if let Some(st) = stamp {
        part.varint(st.0);
    }
    let pos_ok = part.out.len() == pos_len && payload.get(..pos_len) == Some(&part.out[..]);
    // the payload's length prefix: the length written, where the prefix lies
    part.out.clear();
    part.varint(payload.len() as u64);
    let lp_ok = frame_len.saturating_add(part.out.len()) == payload_at
        && rec.out.get(frame_len..payload_at) == Some(&part.out[..]);
    let ok = rec.out.get(..4) == Some(&header.magic[..])
        && rec.out.get(frame_len.saturating_sub(1)) == Some(&kind)
        && lp_ok
        && pos_ok
        && tail_ok
        && payload.len() == pos_len.saturating_add(sec_len).saturating_add(tail_len)
        && rec.out.get(covered..) == Some(&crc.to_le_bytes()[..]);
    // a record over `record_bytes` is the size's refusal, as `record` gives it
    if rec.out.len() > limits.record_bytes {
        return Err(DecodeRefusal::FrameTooLarge);
    }
    if !ok {
        return Err(DecodeRefusal::NonCanonical { at: 0 });
    }
    Ok(rec.out)
}

/// The update's decode-back, as [`BodyOrigin`] rules.
fn decode_back(
    upd: &[u8],
    body: &Body,
    limits: &Limits,
    origin: BodyOrigin,
) -> Result<(), DecodeRefusal> {
    // whether a release build decodes this one back
    let release_runs = match origin {
        BodyOrigin::Built => true,
        BodyOrigin::AsDecoded { wire_bytes } => upd.len() as u64 != wire_bytes,
    };
    let checked_build = test_or_debug!() && !release_path();
    if !release_runs && !checked_build {
        return Ok(());
    }
    let verdict = verify_update(upd, body, limits);
    // test and debug builds: the full decode-back beside the streaming verify,
    // verdict for verdict
    if checked_build {
        let full = full_decode_back(upd, body, limits);
        assert_eq!(
            verdict, full,
            "K4 verify: the streaming verify and the decode-back disagree, on an update of {} bytes",
            upd.len()
        );
    }
    // test and debug builds: the decode-back stays, as a live check of the premise
    if checked_build && matches!(origin, BodyOrigin::AsDecoded { .. }) {
        assert!(verdict.is_ok() && !release_runs, "an update's own body didn't round trip through the paired encoder: {verdict:?}, length {} against the decoded update's", upd.len());
    }
    verdict
}

/// The update's decode-back without
/// materialising. The streaming verify ([`frame::walk_update`]) reads `upd` against `body` with
/// nothing built; it passes only an update the full decode-back would pass. On anything else (a
/// mismatch, a refusal, a shape it doesn't take) the full decode-back runs and its verdict is
/// returned, so every refusal is the decoder's own.
fn verify_update(upd: &[u8], body: &Body, limits: &Limits) -> Result<(), DecodeRefusal> {
    if frame::walk_update(upd, body, limits) {
        return Ok(());
    }
    full_decode_back(upd, body, limits)
}

/// The full decode-back: `upd` decoded in full and compared with `body` (K4's fallback, and its
/// cross-check in test and debug builds).
fn full_decode_back(upd: &[u8], body: &Body, limits: &Limits) -> Result<(), DecodeRefusal> {
    match frame::decode_update(upd, limits) {
        Ok(back) if &back == body => Ok(()),
        Ok(_) => Err(DecodeRefusal::NonCanonical { at: 0 }),
        Err(e) => Err(e),
    }
}

const fn release_path() -> bool {
    false
}
