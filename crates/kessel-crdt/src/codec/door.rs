//! The decode entry points, as signatures.

use crate::codec::body::Body;
use crate::codec::id::{Version, VersionVector, VvPart};
use crate::codec::record::Record;
use crate::codec::{frame, record, Canonical, DecodeRefusal, Limits, Untrusted};

mod sealed {
    /// Implemented only by [`super::Codec`]. The supertrait that seals [`super::Door`].
    pub trait Sealed {}
}

/// The one door. Each method decodes one kind of input completely (bounds, canonical form,
/// UTF-8, JS-safe integers) into the codec's owned, validated form, or refuses it whole.
///
/// The decoded forms are associated types so that only this crate can build them: a value
/// of `Self::Update` is proof that its bytes passed the door. `kessel-crdt` then checks it
/// against a document (parents, ownership, equivocation, schema: its admission step) before
/// anything is applied.
///
/// [`Codec`] implements it; the internal decoders it calls stay `pub(crate)` (the
/// `compile_fail` doc test on [`Codec`] shows they can't be reached from outside).
///
/// Sealed: implemented only by [`Codec`], so methods can be added later.
pub trait Door: sealed::Sealed {
    /// A decoded, bounded, canonical update: events with their runs, parents, lamport and
    /// content. [`Limits::events_per_update`] bounds its roots, runs, total segments and tables,
    /// not the scalars inside a segment, whose size [`Limits::string_bytes_per_op`] and
    /// [`Limits::record_bytes`] bound.
    type Update;
    /// A decoded record sequence (the store's bytes for one document).
    type Records;

    /// A wire or relay update. The cost is linear in `input`'s length.
    ///
    /// An update's bytes carry no checksum: whatever carries them has to make sure they arrive
    /// undamaged.
    fn decode_update(input: Untrusted<'_>, limits: &Limits) -> Result<Self::Update, DecodeRefusal>;

    /// A peer's version vector in one frame (kind 2): at most [`Limits::vv_part_limit`]
    /// bytes, its entries bounded by its bytes only.
    fn decode_version_vector(
        input: Untrusted<'_>,
        limits: &Limits,
    ) -> Result<VersionVector, DecodeRefusal>;

    /// One part of a peer's version vector (kind 4, "vv range"): at most
    /// [`Limits::vv_part_limit`] bytes, its entries bounded by its bytes only, its limits hint a
    /// fixed set of three varints (a longer one: `CountOverBound { bound: "vv_hint" }`).
    fn decode_vv_part(input: Untrusted<'_>, limits: &Limits) -> Result<VvPart, DecodeRefusal>;

    /// An encoded frontier (a version a host stored: a named version, an undo base): at most
    /// `frame_bytes`, its IDs bounded by its bytes only.
    fn decode_version(input: Untrusted<'_>, limits: &Limits) -> Result<Version, DecodeRefusal>;

    /// A document's store records, as the host's store holds them.
    fn decode_records(
        input: Untrusted<'_>,
        limits: &Limits,
    ) -> Result<Self::Records, DecodeRefusal>;
}

/// The codec: the one implementation of [`Door`].
///
/// Every public decode goes through it. The internal decoders are not reachable:
///
/// ```compile_fail
/// let _ = kessel_crdt::codec::frame::decode_update(&[], &kessel_crdt::codec::DEFAULT_LIMITS);
/// ```
///
/// ```compile_fail
/// // ... and so is the body reader.
/// let _ = kessel_crdt::codec::body::read_body;
/// ```
///
/// ```compile_fail
/// // ... and a decoded form can't be built without decoding.
/// let _ = kessel_crdt::codec::Update { body: Default::default() };
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct Codec;

impl sealed::Sealed for Codec {}

impl Door for Codec {
    type Update = Update;
    type Records = Records;

    fn decode_update(input: Untrusted<'_>, limits: &Limits) -> Result<Update, DecodeRefusal> {
        frame::decode_update(input.0, limits).map(|body| Update { body })
    }

    fn decode_version_vector(
        input: Untrusted<'_>,
        limits: &Limits,
    ) -> Result<VersionVector, DecodeRefusal> {
        frame::decode_version_vector(input.0, limits)
    }

    fn decode_vv_part(input: Untrusted<'_>, limits: &Limits) -> Result<VvPart, DecodeRefusal> {
        frame::decode_vv_part(input.0, limits)
    }

    fn decode_version(input: Untrusted<'_>, limits: &Limits) -> Result<Version, DecodeRefusal> {
        frame::decode_version(input.0, limits)
    }

    fn decode_records(input: Untrusted<'_>, limits: &Limits) -> Result<Records, DecodeRefusal> {
        record::decode_records(input.0, limits).map(Records)
    }
}

/// A decoded update: proof that its bytes passed the door. Only [`Codec`] builds one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Update {
    body: Body,
}

impl Update {
    /// The events.
    pub fn body(&self) -> &Body {
        &self.body
    }

    /// The events, owned.
    pub fn into_body(self) -> Body {
        self.body
    }

    /// Its canonical bytes: exactly the bytes it was decoded from, in a new buffer.
    pub fn to_canonical(&self) -> Canonical {
        Canonical::new(frame::write_update(&self.body))
    }
}

/// A decoded record sequence: proof that its bytes passed the door. Only [`Codec`] builds
/// one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Records(Vec<Record>);

impl Records {
    /// The records, in order.
    pub fn as_slice(&self) -> &[Record] {
        &self.0
    }

    /// The records, owned.
    pub fn into_vec(self) -> Vec<Record> {
        self.0
    }

    /// Their canonical bytes, concatenated: exactly the bytes they were decoded from.
    pub fn to_canonical(&self) -> Canonical {
        let mut out = Vec::new();
        for r in &self.0 {
            out.extend_from_slice(&record::write_record(r));
        }
        Canonical::new(out)
    }
}
