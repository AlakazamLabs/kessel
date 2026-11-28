//! The two ends of the door: [`Untrusted`] in, [`Canonical`] out.

/// Bytes from outside the engine: a client update, a peer's state vector, a stored record
/// sequence, an encoded relative position.
///
/// Wrapping is not a check: the type marks the door. The checks are the decoder's
/// ([`crate::codec::Door`]), and they are the same for wire and store bytes.
#[derive(Clone, Copy, Debug)]
pub struct Untrusted<'a>(pub &'a [u8]);

/// Only this crate constructs one ([`crate::codec::encode`], and the `to_canonical` methods of the
/// decoded forms). Read it as `&[u8]` or turn it into a `Vec<u8>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Canonical(Vec<u8>);

impl Canonical {
    /// Wrap bytes this crate encoded.
    pub(crate) fn new(bytes: Vec<u8>) -> Canonical {
        Canonical(bytes)
    }

    /// The bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// The bytes, owned.
    pub fn into_vec(self) -> Vec<u8> {
        self.0
    }

    /// Their length.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether there are none (never, for a frame or record).
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl AsRef<[u8]> for Canonical {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}
