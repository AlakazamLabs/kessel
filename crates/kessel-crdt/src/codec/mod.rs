//! The one strict decoder and canonical encoder of the MPC engine.
//!
//! The decoder and encoder for text ops (inserts with origin placement, deletes by ID run,
//! purged content) and the structured ops.
//!
//! What this crate owns:
//! - [`id`]: the identities every byte format carries: agents, sequence numbers, lamport
//!   times, event IDs and runs of them, versions. `kessel-crdt` re-exports them.
//! - [`Untrusted`]: the only way bytes enter the engine. There is no "trusted" decode path
//!   that checks less: store records, wire updates, state vectors and relative
//!   positions all come in as `Untrusted` and pass the same checks.
//! - [`Canonical`]: the only way bytes leave it. Every output is the engine's own canonical
//!   re-encoding, never a slice of input.
//! - [`Limits`]: the decoder bounds table. The decoder enforces
//!   them; the host chooses them.
//! - [`format`](mod@format): the store record header and section layout.
//! - [`Door`]: the decode entry points, implemented by [`Codec`]. Internal decoders stay
//!   `pub(crate)`. The decoded forms ([`Update`], [`Records`]) are built only by the codec.
//! - [`encode`]: the canonical encoders, which refuse what the decoder would refuse.
//! - [`Body`] and the types under it: the events a wire update or a log record carries.
//! - [`DecodeRefusal`]: why bytes were refused, each with a stable `MPCE-E162`–`E173` code.
//!
//! Rules every later step keeps:
//! - every decoded count is bounded by the bytes remaining and by [`Limits`] before anything
//!   is allocated;
//! - an n-byte input decodes to at most n runs, n values and 64·n + 4 KiB of allocation;
//! - nesting is decoded iteratively and refused past depth 32 (the formats have no
//!   nesting: a fixed hierarchy of frame, section, run and segment, read by flat loops, and no
//!   function in this crate recurses; E167 waits for the grids value encoding);
//! - no panic, no `unwrap`, no unchecked indexing or arithmetic (the clippy denies below);
//! - for every accepted input `b`, `encode(decode(b)) == b`.
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]

// a check point that checks nothing
macro_rules! planted_check {
    ($payload:expr, $input_len:expr, $limits:expr) => {};
}

/// `true` in test and debug builds (each build's form is a whole item).
#[cfg(debug_assertions)]
macro_rules! test_or_debug {
    () => {
        true
    };
}
// release builds: false
#[cfg(not(debug_assertions))]
macro_rules! test_or_debug {
    () => {
        false
    };
}

pub mod encode;
pub mod format;
pub mod id;

#[cfg(feature = "unstable-history-archive")]
mod archive_record;
#[cfg(feature = "unstable-history-archive")]
pub use archive_record::{
    torn_archive, AnchorExt, AnchorExtRefusal, ArchiveBody, ArchiveRecord, PurgeSealBody,
    SegmentBody, TornArchive, ARCHIVE_ANCHOR_BYTES, MAX_ARCHIVE_SEGMENT_RECORDS,
};
mod body;
mod checkpoint;
mod cursor;
mod door;
#[doc(hidden)]
pub mod engine_internal;
mod frame;
mod limits;
#[cfg(feature = "unstable-history-archive")]
mod purge_pending;
#[cfg(feature = "unstable-history-archive")]
pub use purge_pending::{PurgePendingBody, PurgeTarget, MAX_PURGE_PENDING_PARTS};
mod record;
mod refusal;
mod stable_record;
pub mod structured;
mod untrusted;

pub use body::{
    merge_run_max_bytes, Body, ContentPiece, EventRun, LeftOrigin, Merge, ProvPiece, RightOrigin,
    RunMeta, Segment, Side, TextDelete, TextInsert, TextPurge, MAX_CHANGE_META_BYTES,
};
pub use checkpoint::{
    Checkpoint, CheckpointChange, CheckpointFloor, CheckpointFloorEntry, CheckpointPrefix,
    CheckpointRoot, CheckpointRun, GraphVersion, Placement, MAX_RECENT,
};
pub use cursor::bound_for as alloc_bound;
pub use door::{Codec, Door, Records, Update};
pub use frame::WIRE_VERSION;
#[cfg(feature = "unstable-history-archive")]
pub use limits::ARCHIVE_SEGMENT_FRAME_OVERHEAD;
pub use limits::{Limits, DEFAULT_LIMITS};
pub use record::{split_records, Record, RecordBody, CHECKPOINT_MAC_BYTES, RECORD_MAC_BYTES};
pub use structured::{
    ContentValue, ElemOpKind, ListElemOp, ListInsert, ListMove, ListSet, MapWrite,
    MAX_LIST_KEY_BYTES, MAX_MAP_KEY_BYTES,
};
/// The least checkpoint part these limits must allow: public
/// next to [`Limits`], since a host sizes `checkpoint_part_bytes` and `record_bytes` with it
/// (the engine refuses a part below it, `MPCE-E987`).
/// A function, not a re-export, so the public API lists its
/// signature (a re-export of a hidden module lists as a bare `pub use`).
pub const fn checkpoint_entry_part_bytes(limits: &Limits) -> usize {
    engine_internal::ckpt::checkpoint_entry_part_bytes(limits)
}
pub use refusal::DecodeRefusal;
pub use untrusted::{Canonical, Untrusted};
