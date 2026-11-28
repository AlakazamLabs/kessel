//! Kani proofs KN1, KN2 and KN8, compiled only under `cargo kani`
//! (`cfg(kani)`). Every harness is a bounded model check over **all** inputs up to its size:
//! Kani also checks, without being asked, that nothing panics, overflows, indexes out of
//! bounds or runs a loop past its unwind bound (an unwinding assertion fails the proof).
//!
//! - **KN1** (varint): every input of ≤ 11 bytes (the reader reads at most 10, so this is
//!   complete for u64): no panic; on Ok, at most 10 bytes were read and the value's minimal
//!   encoding is exactly those bytes (so a non-minimal encoding is never accepted); and every
//!   u64 encodes to ≤ 10 bytes that decode back to it.
//! - **KN2** (count bound): `bounded_count` with `c`, `remaining` and `limit` over their whole
//!   types and `min_entry` over 0..=64 (every call site passes a constant ≤ 19): Ok exactly
//!   when the count is within `limit` and `remaining / min_entry`, and then
//!   `count · min_entry ≤ remaining`; the same without the product for any `min_entry`; and
//!   `Reader::count` over every input of ≤ 16 bytes with symbolic `min_entry` and `limit`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]

use crate::codec::cursor::{bounded_count, Reader, Writer};
use crate::codec::{Body, Codec, Door, RecordBody, Segment, Untrusted, DEFAULT_LIMITS};

fn enc(v: u64) -> Vec<u8> {
    let mut w = Writer::default();
    w.varint(v);
    w.out
}

/// A symbolic input of at most `N` bytes: the first `len` of `N` symbolic bytes.
fn input<const N: usize>() -> ([u8; N], usize) {
    let b: [u8; N] = kani::any();
    let len: usize = kani::any();
    kani::assume(len <= N);
    (b, len)
}

// ---- KN1

/// KN1, decode side: every input of ≤ 11 bytes.
#[kani::proof]
#[kani::unwind(12)]
fn kn1_varint_decode() {
    let (b, len) = input::<11>();
    let s = &b[..len];
    let mut r = Reader::new(s, 0);
    if let Ok(v) = r.varint() {
        let used = len - r.remaining();
        assert!((1..=10).contains(&used));
        assert!(enc(v).as_slice() == &s[..used]);
    }
}

/// KN1, encode side: every u64 encodes to ≤ 10 bytes that decode back to it, consuming all.
#[kani::proof]
#[kani::unwind(12)]
fn kn1_varint_encode_decode() {
    let v: u64 = kani::any();
    let e = enc(v);
    assert!(!e.is_empty() && e.len() <= 10);
    let mut r = Reader::new(&e, 0);
    assert!(r.varint() == Ok(v));
    assert!(r.remaining() == 0);
}

// ---- KN2

/// KN2 on the bound itself: `c`, `remaining` and `limit` over their whole types, `min_entry`
/// over 0..=64 (every call site passes a constant of at most 19, `MIN_RECORD_BYTES`; 0 is
/// read as 1). Ok exactly when the count fits, and then `count · min_entry ≤ remaining`.
#[kani::proof]
fn kn2_bounded_count() {
    let c: u64 = kani::any();
    let remaining: usize = kani::any();
    let min_entry: usize = kani::any();
    kani::assume(min_entry <= 64);
    let limit: u64 = kani::any();
    let m = min_entry.max(1);
    let fits = c <= limit && c <= (remaining / m) as u64;
    match bounded_count(c, remaining, min_entry, limit, "x") {
        Ok(n) => {
            assert!(fits);
            assert!(n as u64 == c);
            assert!(matches!(n.checked_mul(m), Some(bytes) if bytes <= remaining));
        }
        Err(_) => assert!(!fits),
    }
}

#[kani::proof]
fn kn2_bounded_count_any_min() {
    let c: u64 = kani::any();
    let remaining: usize = kani::any();
    let min_entry: usize = kani::any();
    let limit: u64 = kani::any();
    let fits = c <= limit && c <= (remaining / min_entry.max(1)) as u64;
    match bounded_count(c, remaining, min_entry, limit, "x") {
        Ok(n) => assert!(fits && n as u64 == c),
        Err(_) => assert!(!fits),
    }
}

/// KN2 through the reader: every input of ≤ 16 bytes, symbolic `min_entry` and `limit`. The
/// count's own bytes are not entry bytes.
#[kani::proof]
#[kani::unwind(17)]
fn kn2_reader_count() {
    let (b, len) = input::<16>();
    let s = &b[..len];
    let min_entry: usize = kani::any();
    let limit: u64 = kani::any();
    let mut plain = Reader::new(s, 0);
    let c = plain.varint();
    let mut r = Reader::new(s, 0);
    match r.count(min_entry, limit, "x") {
        Ok(n) => {
            assert!(c == Ok(n as u64));
            assert!(n as u64 <= limit);
            assert!(r.remaining() == plain.remaining());
            assert!(
                matches!(n.checked_mul(min_entry.max(1)), Some(bytes) if bytes <= r.remaining())
            );
        }
        Err(_) => {
            if let Ok(c) = c {
                assert!(!(c <= limit && c <= (plain.remaining() / min_entry.max(1)) as u64));
            }
        }
    }
}

// ---- KN8

/// The values a body holds: roots, runs, parents, segments and their pieces.
fn body_values(b: &Body) -> usize {
    let mut n = b.roots.len();
    for run in &b.runs {
        n += 1 + run.parents.len();
        for seg in &run.segments {
            n += 1;
            if let Segment::TextInsert(t) = seg {
                n += t.provenance.len() + t.content.len();
            }
        }
    }
    n
}

// ---- KN8 by parts: the header, then every payload behind a valid header
//
// KN8 on a whole symbolic input runs CBMC out of memory even at 8 bytes: the
// symbolic length and header make every loop of every door unroll under symbolic guards. So
// KN8 is split where the doors split: each door is `frame::open` (or the record header), then
// a payload parser that sees only the payload and the input length. `kn8h_frame` proves the
// header half for every input of ≤ 32 bytes; `kn8p_<door>_<P>` proves the payload half for
// every payload of exactly P bytes behind the one header an accepted frame of that length can
// have (a minimal 1-byte length, as P ≤ 127). Together: every frame input of ≤ P + 7 bytes.
// Records: every body of P bytes behind a record header with a 1-byte epoch (< 128), either
// kind, and a correct checksum (so the body parser runs); the record header itself is
// covered by the exhaustive tests, not here. `kn8pd_*` is the decode half alone.

use crate::codec::frame::{open, Kind};

/// The frame header half: through `open`, every input of ≤ 32 bytes is refused, or it is
/// exactly `WIRE_MAGIC 2 kind len` with a minimal `len` equal to the bytes after it.
#[kani::proof]
#[kani::unwind(34)]
fn kn8h_frame() {
    let (b, len) = input::<32>();
    let s = &b[..len];
    let kind = match kani::any::<u8>() % 3 {
        0 => Kind::Update,
        1 => Kind::VersionVector,
        _ => Kind::Version,
    };
    if let Ok(r) = open(s, kind, &DEFAULT_LIMITS) {
        let p = r.remaining();
        let mut w = Writer::default();
        w.bytes(b"MPCS");
        w.u8(2);
        w.u8(kind as u8);
        w.varint(p as u64);
        let h = w.out.len();
        assert!(h + p == len);
        assert!(w.out.as_slice() == &s[..h]);
        assert!(r.rest() == &s[h..]);
    }
}

/// `WIRE_MAGIC 2 kind P` and P symbolic bytes.
fn frame_p<const P: usize>(kind: Kind) -> Vec<u8> {
    let payload: [u8; P] = kani::any();
    let mut w = Writer::default();
    w.bytes(b"MPCS");
    w.u8(2);
    w.u8(kind as u8);
    w.u8(P as u8);
    w.bytes(&payload);
    w.out
}

/// A record: header with a symbolic 1-byte epoch and a symbolic kind of 1 or 3, P symbolic
/// body bytes, and the right checksum.
fn record_p<const P: usize>() -> Vec<u8> {
    let body: [u8; P] = kani::any();
    let epoch: u8 = kani::any();
    kani::assume(epoch < 0x80);
    let kind: u8 = if kani::any() { 1 } else { 3 };
    let mut w = Writer::default();
    w.bytes(&crate::codec::format::STORE_MAGIC);
    w.bytes(&1u16.to_le_bytes());
    w.bytes(&crate::codec::format::ENGINE_NAME);
    w.u8(epoch);
    w.u8(kind);
    w.u8(P as u8);
    w.bytes(&body);
    let c = crate::codec::record::crc32c(&w.out);
    w.bytes(&c.to_le_bytes());
    w.out
}

fn kn8p_update<const P: usize>(round_trip: bool) {
    let s = frame_p::<P>(Kind::Update);
    if let Ok(u) = Codec::decode_update(Untrusted(&s), &DEFAULT_LIMITS) {
        assert!(body_values(u.body()) <= s.len());
        if round_trip {
            assert!(u.to_canonical().as_bytes() == s.as_slice());
        }
    }
}

fn kn8p_version_vector<const P: usize>(round_trip: bool) {
    let s = frame_p::<P>(Kind::VersionVector);
    if let Ok(v) = Codec::decode_version_vector(Untrusted(&s), &DEFAULT_LIMITS) {
        assert!(v.as_slice().len() <= s.len());
        if round_trip {
            assert!(
                crate::codec::encode::version_vector(&v, &DEFAULT_LIMITS)
                    .unwrap()
                    .as_bytes()
                    == s.as_slice()
            );
        }
    }
}

fn kn8p_version<const P: usize>(round_trip: bool) {
    let s = frame_p::<P>(Kind::Version);
    if let Ok(v) = Codec::decode_version(Untrusted(&s), &DEFAULT_LIMITS) {
        assert!(v.as_slice().len() <= s.len());
        if round_trip {
            assert!(
                crate::codec::encode::version(&v, &DEFAULT_LIMITS)
                    .unwrap()
                    .as_bytes()
                    == s.as_slice()
            );
        }
    }
}

fn kn8p_records<const P: usize>(round_trip: bool) {
    let s = record_p::<P>();
    if let Ok(rs) = Codec::decode_records(Untrusted(&s), &DEFAULT_LIMITS) {
        let mut n = 0usize;
        for r in rs.as_slice() {
            n += 1;
            match &r.body {
                RecordBody::Log { body, .. } => n += body_values(body),
                RecordBody::Compaction { rewritten, .. } => n += rewritten.len(),
                RecordBody::Header(_) => {}
                RecordBody::Checkpoint(c) => {
                    n += c.changes.len() + c.roots.iter().map(|r| r.runs.len()).sum::<usize>()
                }
                _ => n += 1,
            }
        }
        assert!(n <= s.len());
        if round_trip {
            assert!(rs.to_canonical().as_bytes() == s.as_slice());
        }
    }
}

#[kani::proof]
#[kani::unwind(11)]
fn kn8p_version_vector_2() {
    kn8p_version_vector::<2>(true)
}

#[kani::proof]
#[kani::unwind(11)]
fn kn8pd_version_vector_2() {
    kn8p_version_vector::<2>(false)
}

#[kani::proof]
#[kani::unwind(13)]
fn kn8p_version_vector_4() {
    kn8p_version_vector::<4>(true)
}

#[kani::proof]
#[kani::unwind(13)]
fn kn8pd_version_vector_4() {
    kn8p_version_vector::<4>(false)
}

#[kani::proof]
#[kani::unwind(15)]
fn kn8p_version_vector_6() {
    kn8p_version_vector::<6>(true)
}

#[kani::proof]
#[kani::unwind(15)]
fn kn8pd_version_vector_6() {
    kn8p_version_vector::<6>(false)
}

#[kani::proof]
#[kani::unwind(17)]
fn kn8p_version_vector_8() {
    kn8p_version_vector::<8>(true)
}

#[kani::proof]
#[kani::unwind(17)]
fn kn8pd_version_vector_8() {
    kn8p_version_vector::<8>(false)
}

#[kani::proof]
#[kani::unwind(21)]
fn kn8p_version_vector_12() {
    kn8p_version_vector::<12>(true)
}

#[kani::proof]
#[kani::unwind(21)]
fn kn8pd_version_vector_12() {
    kn8p_version_vector::<12>(false)
}

#[kani::proof]
#[kani::unwind(25)]
fn kn8p_version_vector_16() {
    kn8p_version_vector::<16>(true)
}

#[kani::proof]
#[kani::unwind(25)]
fn kn8pd_version_vector_16() {
    kn8p_version_vector::<16>(false)
}

#[kani::proof]
#[kani::unwind(11)]
fn kn8p_version_2() {
    kn8p_version::<2>(true)
}

#[kani::proof]
#[kani::unwind(11)]
fn kn8pd_version_2() {
    kn8p_version::<2>(false)
}

#[kani::proof]
#[kani::unwind(13)]
fn kn8p_version_4() {
    kn8p_version::<4>(true)
}

#[kani::proof]
#[kani::unwind(13)]
fn kn8pd_version_4() {
    kn8p_version::<4>(false)
}

#[kani::proof]
#[kani::unwind(15)]
fn kn8p_version_6() {
    kn8p_version::<6>(true)
}

#[kani::proof]
#[kani::unwind(15)]
fn kn8pd_version_6() {
    kn8p_version::<6>(false)
}

#[kani::proof]
#[kani::unwind(17)]
fn kn8p_version_8() {
    kn8p_version::<8>(true)
}

#[kani::proof]
#[kani::unwind(17)]
fn kn8pd_version_8() {
    kn8p_version::<8>(false)
}

#[kani::proof]
#[kani::unwind(21)]
fn kn8p_version_12() {
    kn8p_version::<12>(true)
}

#[kani::proof]
#[kani::unwind(21)]
fn kn8pd_version_12() {
    kn8p_version::<12>(false)
}

#[kani::proof]
#[kani::unwind(25)]
fn kn8p_version_16() {
    kn8p_version::<16>(true)
}

#[kani::proof]
#[kani::unwind(25)]
fn kn8pd_version_16() {
    kn8p_version::<16>(false)
}

#[kani::proof]
#[kani::unwind(11)]
fn kn8p_update_2() {
    kn8p_update::<2>(true)
}

#[kani::proof]
#[kani::unwind(11)]
fn kn8pd_update_2() {
    kn8p_update::<2>(false)
}

#[kani::proof]
#[kani::unwind(13)]
fn kn8p_update_4() {
    kn8p_update::<4>(true)
}

#[kani::proof]
#[kani::unwind(13)]
fn kn8pd_update_4() {
    kn8p_update::<4>(false)
}

#[kani::proof]
#[kani::unwind(15)]
fn kn8p_update_6() {
    kn8p_update::<6>(true)
}

#[kani::proof]
#[kani::unwind(15)]
fn kn8pd_update_6() {
    kn8p_update::<6>(false)
}

#[kani::proof]
#[kani::unwind(17)]
fn kn8p_update_8() {
    kn8p_update::<8>(true)
}

#[kani::proof]
#[kani::unwind(17)]
fn kn8pd_update_8() {
    kn8p_update::<8>(false)
}

#[kani::proof]
#[kani::unwind(21)]
fn kn8p_update_12() {
    kn8p_update::<12>(true)
}

#[kani::proof]
#[kani::unwind(21)]
fn kn8pd_update_12() {
    kn8p_update::<12>(false)
}

#[kani::proof]
#[kani::unwind(25)]
fn kn8p_update_16() {
    kn8p_update::<16>(true)
}

#[kani::proof]
#[kani::unwind(25)]
fn kn8pd_update_16() {
    kn8p_update::<16>(false)
}

#[kani::proof]
#[kani::unwind(24)]
fn kn8p_records_2() {
    kn8p_records::<2>(true)
}

#[kani::proof]
#[kani::unwind(24)]
fn kn8pd_records_2() {
    kn8p_records::<2>(false)
}

#[kani::proof]
#[kani::unwind(26)]
fn kn8p_records_4() {
    kn8p_records::<4>(true)
}

#[kani::proof]
#[kani::unwind(26)]
fn kn8pd_records_4() {
    kn8p_records::<4>(false)
}

#[kani::proof]
#[kani::unwind(28)]
fn kn8p_records_6() {
    kn8p_records::<6>(true)
}

#[kani::proof]
#[kani::unwind(28)]
fn kn8pd_records_6() {
    kn8p_records::<6>(false)
}

#[kani::proof]
#[kani::unwind(30)]
fn kn8p_records_8() {
    kn8p_records::<8>(true)
}

#[kani::proof]
#[kani::unwind(30)]
fn kn8pd_records_8() {
    kn8p_records::<8>(false)
}

#[kani::proof]
#[kani::unwind(34)]
fn kn8p_records_12() {
    kn8p_records::<12>(true)
}

#[kani::proof]
#[kani::unwind(34)]
fn kn8pd_records_12() {
    kn8p_records::<12>(false)
}

#[kani::proof]
#[kani::unwind(38)]
fn kn8p_records_16() {
    kn8p_records::<16>(true)
}

#[kani::proof]
#[kani::unwind(38)]
fn kn8pd_records_16() {
    kn8p_records::<16>(false)
}
