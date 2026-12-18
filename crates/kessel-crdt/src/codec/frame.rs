//! Wire frames: `WIRE_MAGIC | version u8 | kind u8 | len varint | payload`, and the
//! payloads this crate owns: an update, a version vector, a version, a version-vector part
//! ("vv range").

use crate::codec::body::{read_body, walk_update_body, write_body, Body, BodyKind};
use crate::codec::cursor::{Budget, Reader, Writer};
use crate::codec::format::WIRE_MAGIC;
use crate::codec::id::{
    AgentId, EventId, LimitsHint, Seq, Version, VersionVector, VvPart, MAX_JS_SAFE,
};
use crate::codec::{DecodeRefusal, Limits};

/// `mpc-sync v2`.
pub const WIRE_VERSION: u8 = 2;

/// The frame kinds this crate decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Update = 0x01,
    VersionVector = 0x02,
    Version = 0x03,
    VvRange = 0x04,
}

/// The varints a limits hint holds (frame_bytes, events_per_update, agents_per_relay): a hint
/// is these or nothing, and a longer one is refused (`CountOverBound { bound: "vv_hint" }`).
pub(crate) const HINT_FIELDS: u64 = 3;

const MIN_VV_ENTRY: usize = 2;
const MIN_VERSION_ENTRY: usize = 2;

/// Open a frame of `kind`: the size limit first (E171), then magic (E169), version and kind
/// (E165), then a length that must match what is left exactly (E162 / E164). Returns the
/// payload reader.
pub(crate) fn open<'a>(
    input: &'a [u8],
    kind: Kind,
    limits: &Limits,
) -> Result<Reader<'a>, DecodeRefusal> {
    open_under(input, kind, limits.frame_bytes)
}

/// [`open`] with the size limit `max` (a version-vector frame: `Limits::vv_part_limit`).
pub(crate) fn open_under(
    input: &[u8],
    kind: Kind,
    max: usize,
) -> Result<Reader<'_>, DecodeRefusal> {
    if input.len() > max {
        return Err(DecodeRefusal::FrameTooLarge);
    }
    let mut r = Reader::new(input, 0);
    let magic = r
        .bytes(WIRE_MAGIC.len())
        .map_err(|_| short_magic(input, &WIRE_MAGIC))?;
    if magic != WIRE_MAGIC {
        return Err(DecodeRefusal::BadMagic);
    }
    let vat = r.offset();
    if r.u8()? != WIRE_VERSION {
        return Err(DecodeRefusal::UnknownField { at: vat });
    }
    let kat = r.offset();
    if r.u8()? != kind as u8 {
        return Err(DecodeRefusal::UnknownField { at: kat });
    }
    let lat = r.offset();
    let len = r.varint()?;
    let len = usize::try_from(len).map_err(|_| DecodeRefusal::Truncated { at: lat })?;
    if len > r.remaining() {
        return Err(DecodeRefusal::Truncated { at: lat });
    }
    if len < r.remaining() {
        return Err(DecodeRefusal::TrailingBytes {
            count: r.remaining().saturating_sub(len),
        });
    }
    r.sub(len, true)
}

/// An input shorter than the magic: a prefix of it is `Truncated`, anything else `BadMagic`.
pub(crate) fn short_magic(input: &[u8], magic: &[u8; 4]) -> DecodeRefusal {
    if magic.starts_with(input) {
        DecodeRefusal::Truncated { at: 0 }
    } else {
        DecodeRefusal::BadMagic
    }
}

pub(crate) fn write_frame(kind: Kind, payload: &[u8]) -> Vec<u8> {
    let mut w = Writer::default();
    write_frame_into(&mut w, kind, payload);
    w.out
}

pub(crate) fn write_frame_into(w: &mut Writer, kind: Kind, payload: &[u8]) {
    write_frame_header(w, kind, payload.len());
    w.bytes(payload);
}

/// A frame's own bytes before a payload of `len` bytes: magic, version, kind, the length prefix.
pub(crate) fn write_frame_header(w: &mut Writer, kind: Kind, len: usize) {
    w.bytes(&WIRE_MAGIC);
    w.u8(WIRE_VERSION);
    w.u8(kind as u8);
    w.varint(len as u64);
}

// --- update

pub(crate) fn decode_update(input: &[u8], limits: &Limits) -> Result<Body, DecodeRefusal> {
    let mut budget = Budget::for_input(input.len(), limits);
    let mut r = open(input, Kind::Update, limits)?;
    planted_check!(r.rest(), input.len(), limits);
    let body = read_body(&mut r, BodyKind::Update, limits, &mut budget)?;
    r.finish()?;
    Ok(body)
}

/// Whether `input` is an update that
/// [`decode_update`] decodes to exactly `body`, checked with nothing built: [`decode_update`]'s
/// frame, budget and end, and [`crate::codec::body::walk_update_body`] between. `true` says what
/// `decode_update(input, limits) == Ok(body)` says; `false` says nothing (the caller decodes in
/// full, and that verdict stands). The planted builds' payload check isn't walked: there, `false`.
pub(crate) fn walk_update(input: &[u8], body: &Body, limits: &Limits) -> bool {
    if false {
        return false;
    }
    let mut budget = Budget::for_input(input.len(), limits);
    let Ok(mut r) = open(input, Kind::Update, limits) else {
        return false;
    };
    walk_update_body(&mut r, body, limits, &mut budget) && r.finish().is_ok()
}

/// [`walk_update`] of an update's sections without their frame (a record holds them so), with no
/// more budget than the frame would have.
pub(crate) fn walk_sections(secs: &[u8], body: &Body, limits: &Limits) -> bool {
    let mut budget = Budget::for_input(secs.len(), limits);
    let mut r = Reader::new(secs, 0);
    walk_update_body(&mut r, body, limits, &mut budget) && r.finish().is_ok()
}

pub(crate) fn write_update(b: &Body) -> Vec<u8> {
    let mut w = Writer::default();
    write_body(&mut w, b, BodyKind::Update);
    write_frame(Kind::Update, &w.out)
}

// --- version vector: count, then (agent delta ≥ 1, seq ≥ 1) per entry. The frame is bounded by
// `Limits::vv_part_limit` and the count by the bytes left only (no agents bound).

pub(crate) fn decode_version_vector(
    input: &[u8],
    limits: &Limits,
) -> Result<VersionVector, DecodeRefusal> {
    let mut budget = Budget::for_input(input.len(), limits);
    let mut r = open_under(input, Kind::VersionVector, limits.vv_part_limit())?;
    planted_check!(r.rest(), input.len(), limits);
    let out = read_vv_entries(&mut r, 0, None, &mut budget)?;
    r.finish()?;
    VersionVector::from_sorted(out).ok_or(DecodeRefusal::NonCanonical { at: 0 })
}

/// A count, then that many (agent delta ≥ 1, seq ≥ 1) entries, agents after `prev` and, with
/// `hi`, below it. The count is bounded by the bytes left only.
fn read_vv_entries(
    r: &mut Reader<'_>,
    mut prev: u64,
    hi: Option<u64>,
    budget: &mut Budget,
) -> Result<Vec<(AgentId, Seq)>, DecodeRefusal> {
    let n = r.count(MIN_VV_ENTRY, u64::MAX, "vv_part_bytes")?;
    let mut out: Vec<(AgentId, Seq)> = budget.vec(n)?;
    for _ in 0..n {
        let at = r.offset();
        let delta = r.js_nonzero()?;
        let agent = prev
            .checked_add(delta)
            .filter(|&a| a <= MAX_JS_SAFE)
            .ok_or(DecodeRefusal::IntOverJsSafe { at })?;
        if hi.is_some_and(|h| agent >= h) {
            return Err(DecodeRefusal::NonCanonical { at });
        }
        let agent = AgentId::new(agent).ok_or(DecodeRefusal::NonCanonical { at })?;
        let seq = Seq::new(r.js_nonzero()?);
        prev = agent.get();
        out.push((agent, seq));
    }
    Ok(out)
}

fn write_vv_entries(w: &mut Writer, v: &VersionVector, mut prev: u64) {
    w.varint(v.as_slice().len() as u64);
    for (a, s) in v.as_slice() {
        w.varint(a.get().saturating_sub(prev));
        w.varint(s.get());
        prev = a.get();
    }
}

pub(crate) fn write_version_vector(v: &VersionVector) -> Vec<u8> {
    let mut w = Writer::default();
    write_vv_entries(&mut w, v, 0);
    write_frame(Kind::VersionVector, &w.out)
}

// --- version-vector part (kind 4, "vv range"): lo ≥ 1, hi (0: the end of the ID space, else
// > lo), the hint's varint count (0 or HINT_FIELDS) and the hint (frame_bytes, events_per_update,
// agents_per_relay, each ≥ 1), then the entries as kind 2's with agents in [lo, hi). The frame is
// bounded by `Limits::vv_part_limit`.

pub(crate) fn decode_vv_part(input: &[u8], limits: &Limits) -> Result<VvPart, DecodeRefusal> {
    let mut budget = Budget::for_input(input.len(), limits);
    let mut r = open_under(input, Kind::VvRange, limits.vv_part_limit())?;
    planted_check!(r.rest(), input.len(), limits);
    let at = r.offset();
    let lo = AgentId::new(r.js_nonzero()?).ok_or(DecodeRefusal::NonCanonical { at })?;
    let at = r.offset();
    let hi = match r.js()? {
        0 => None,
        h if h > lo.get() => Some(AgentId::new(h).ok_or(DecodeRefusal::NonCanonical { at })?),
        _ => return Err(DecodeRefusal::NonCanonical { at }),
    };
    let at = r.offset();
    let hint = match r.varint()? {
        0 => None,
        HINT_FIELDS => {
            let frame_bytes = r.js_nonzero()?;
            let mut small = || -> Result<u32, DecodeRefusal> {
                let at = r.offset();
                u32::try_from(r.js_nonzero()?).map_err(|_| DecodeRefusal::NonCanonical { at })
            };
            let events_per_update = small()?;
            let agents_per_relay = small()?;
            Some(LimitsHint::new(
                frame_bytes,
                events_per_update,
                agents_per_relay,
            ))
        }
        n if n > HINT_FIELDS => return Err(DecodeRefusal::CountOverBound { bound: "vv_hint" }),
        _ => return Err(DecodeRefusal::NonCanonical { at }),
    };
    let out = read_vv_entries(
        &mut r,
        lo.get().saturating_sub(1),
        hi.map(AgentId::get),
        &mut budget,
    )?;
    r.finish()?;
    let entries = VersionVector::from_sorted(out).ok_or(DecodeRefusal::NonCanonical { at: 0 })?;
    VvPart::new(lo, hi, entries, hint).ok_or(DecodeRefusal::NonCanonical { at: 0 })
}

pub(crate) fn write_vv_part(p: &VvPart) -> Vec<u8> {
    let mut w = Writer::default();
    write_vv_part_head(
        &mut w,
        p.lo().get(),
        p.hi().map_or(0, AgentId::get),
        p.hint(),
    );
    write_vv_entries(&mut w, p.entries(), p.lo().get().saturating_sub(1));
    write_frame(Kind::VvRange, &w.out)
}

/// A part's payload before its entries: lo, hi (0: open), the hint.
pub(crate) fn write_vv_part_head(w: &mut Writer, lo: u64, hi: u64, hint: Option<LimitsHint>) {
    w.varint(lo);
    w.varint(hi);
    match hint {
        None => w.varint(0),
        Some(h) => {
            w.varint(HINT_FIELDS);
            w.varint(h.frame_bytes);
            w.varint(u64::from(h.events_per_update));
            w.varint(u64::from(h.agents_per_relay));
        }
    }
}

// --- version: count, then (agent delta ≥ 0, seq) per ID; a zero delta needs a greater seq.

pub(crate) fn decode_version(input: &[u8], limits: &Limits) -> Result<Version, DecodeRefusal> {
    let mut budget = Budget::for_input(input.len(), limits);
    let mut r = open(input, Kind::Version, limits)?;
    planted_check!(r.rest(), input.len(), limits);
    let n = r.count(MIN_VERSION_ENTRY, u64::MAX, "frame_bytes")?;
    let mut out: Vec<EventId> = budget.vec(n)?;
    let mut prev: Option<EventId> = None;
    for _ in 0..n {
        let at = r.offset();
        let delta = r.js()?;
        let base = prev.map_or(0, |p| p.agent.get());
        let agent = base
            .checked_add(delta)
            .filter(|&a| a <= MAX_JS_SAFE)
            .ok_or(DecodeRefusal::IntOverJsSafe { at })?;
        let agent = AgentId::new(agent).ok_or(DecodeRefusal::NonCanonical { at })?;
        let seq = Seq::new(r.js()?);
        let id = EventId { agent, seq };
        if prev.is_some_and(|p| p >= id) {
            return Err(DecodeRefusal::NonCanonical { at });
        }
        prev = Some(id);
        out.push(id);
    }
    r.finish()?;
    Version::from_sorted(out).ok_or(DecodeRefusal::NonCanonical { at: 0 })
}

pub(crate) fn write_version(v: &Version) -> Vec<u8> {
    let mut w = Writer::default();
    w.varint(v.as_slice().len() as u64);
    let mut prev = 0u64;
    for id in v.as_slice() {
        w.varint(id.agent.get().saturating_sub(prev));
        w.varint(id.seq.get());
        prev = id.agent.get();
    }
    write_frame(Kind::Version, &w.out)
}
