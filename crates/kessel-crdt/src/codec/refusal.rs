use crate::codec::format::RecordIndex;

/// A decode refusal. Each variant has one stable code in `MPCE-E162..=E173`, listed on the
/// variant; the code crosses the seam as its string, never as an ordinal. Details carry
/// offsets and counts only, **never input bytes** (they may hold a secret).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeRefusal {
    /// `MPCE-E162` `truncated`: the input ends inside a field.
    Truncated {
        /// Byte offset where the field started.
        at: usize,
    },
    /// `MPCE-E163` `non_canonical`: a varint that isn't minimal, a field out of order or
    /// twice, an unsorted set.
    NonCanonical {
        /// Byte offset of the offending field.
        at: usize,
    },
    /// `MPCE-E164` `trailing_bytes`: bytes after the last field.
    TrailingBytes {
        /// How many.
        count: usize,
    },
    /// `MPCE-E165` `unknown_field`: an unknown field, kind or tag.
    UnknownField {
        /// Byte offset of the tag.
        at: usize,
    },
    /// `MPCE-E165` `unknown_field`, at a field the detail names: a value of it this build doesn't
    /// know (a newer writer's), told apart from damage by the name. Only the archive feature's
    /// records raise it: a purge in progress's version (`purge pending version`) and a flag bit
    /// (`purge pending flag`).
    #[cfg(feature = "unstable-history-archive")]
    UnknownValue {
        /// Byte offset of the field.
        at: usize,
        /// The field, by its name in the format register.
        field: &'static str,
    },
    /// `MPCE-E166` `count_over_bound`: a count over the bytes remaining or over a
    /// [`crate::codec::Limits`] bound, refused before allocating.
    CountOverBound {
        /// Which bound the input went over: a [`crate::codec::Limits`] field name, or another named cap.
        bound: &'static str,
    },
    /// `MPCE-E167` `too_deep` (reserved: this crate never raises it): nesting past depth 32.
    TooDeep,
    /// `MPCE-E168`: decoding refuses input that would allocate more than `Limits::alloc_per_input_byte` bytes per input byte, plus `Limits::alloc_slack`.
    Amplification,
    /// `MPCE-E169` `bad_magic`: not a store record or a wire frame (the magic bytes differ).
    BadMagic,
    /// `MPCE-E170` `checksum`: a record's checksum doesn't match.
    Checksum {
        /// The record.
        record: RecordIndex,
    },
    /// `MPCE-E171` `frame_too_large`, with two meanings:
    /// - **a frame or record over its bound:** a wire frame over [`crate::codec::Limits::frame_bytes`],
    ///   or a store record over [`crate::codec::Limits::record_bytes`];
    /// - **one checkpoint entry over an empty part:** the engine's checkpoint layout
    ///   can't lay out an entry even alone in a part of
    ///   `checkpoint_part_bytes`. Every entry is what one admitted op makes, and `kessel-crdt`
    ///   refuses limits whose part is below `checkpoint_entry_part_bytes` (`MPCE-E987`), so this
    ///   meaning is unreachable at valid limits (only a test that lowers the part reaches it).
    FrameTooLarge,
    /// `MPCE-E172` `bad_utf8`: text content that isn't UTF-8, or a string op boundary off a
    /// scalar.
    BadUtf8 {
        /// Byte offset.
        at: usize,
    },
    /// `MPCE-E173` `int_over_js_safe`: an integer over 2^53 − 1 where the format promises a
    /// JavaScript-safe one.
    IntOverJsSafe {
        /// Byte offset.
        at: usize,
    },
}

impl DecodeRefusal {
    /// Its stable code, `"MPCE-E162"`–`"MPCE-E173"`.
    /// Exhaustive inside this crate: a new variant doesn't compile without a code.
    pub const fn code(&self) -> &'static str {
        match self {
            DecodeRefusal::Truncated { .. } => "MPCE-E162",
            DecodeRefusal::NonCanonical { .. } => "MPCE-E163",
            DecodeRefusal::TrailingBytes { .. } => "MPCE-E164",
            DecodeRefusal::UnknownField { .. } => "MPCE-E165",
            #[cfg(feature = "unstable-history-archive")]
            DecodeRefusal::UnknownValue { .. } => "MPCE-E165",
            DecodeRefusal::CountOverBound { .. } => "MPCE-E166",
            DecodeRefusal::TooDeep => "MPCE-E167",
            DecodeRefusal::Amplification => "MPCE-E168",
            DecodeRefusal::BadMagic => "MPCE-E169",
            DecodeRefusal::Checksum { .. } => "MPCE-E170",
            DecodeRefusal::FrameTooLarge => "MPCE-E171",
            DecodeRefusal::BadUtf8 { .. } => "MPCE-E172",
            DecodeRefusal::IntOverJsSafe { .. } => "MPCE-E173",
        }
    }
}

/// The code, the refusal's name in the notes table and its detail, e.g. `MPCE-E162 truncated at
/// byte 12`. Offsets and counts only, never input bytes.
impl core::fmt::Display for DecodeRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let code = self.code();
        match self {
            DecodeRefusal::Truncated { at } => write!(f, "{code} truncated at byte {at}"),
            DecodeRefusal::NonCanonical { at } => write!(f, "{code} non_canonical at byte {at}"),
            DecodeRefusal::TrailingBytes { count } => {
                write!(f, "{code} trailing_bytes: {count} after the last field")
            }
            DecodeRefusal::UnknownField { at } => write!(f, "{code} unknown_field at byte {at}"),
            #[cfg(feature = "unstable-history-archive")]
            DecodeRefusal::UnknownValue { at, field } => {
                write!(f, "{code} unknown_field: {field} at byte {at}")
            }
            DecodeRefusal::CountOverBound { bound } => {
                write!(f, "{code} count_over_bound: {bound}")
            }
            DecodeRefusal::TooDeep => write!(f, "{code} too_deep"),
            DecodeRefusal::Amplification => write!(f, "{code} amplification"),
            DecodeRefusal::BadMagic => write!(f, "{code} bad_magic"),
            DecodeRefusal::Checksum { record } => {
                write!(f, "{code} checksum at record {}", record.0)
            }
            DecodeRefusal::FrameTooLarge => write!(f, "{code} frame_too_large"),
            DecodeRefusal::BadUtf8 { at } => write!(f, "{code} bad_utf8 at byte {at}"),
            DecodeRefusal::IntOverJsSafe { at } => {
                write!(f, "{code} int_over_js_safe at byte {at}")
            }
        }
    }
}

impl std::error::Error for DecodeRefusal {}
