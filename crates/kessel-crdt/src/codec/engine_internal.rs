//! **No stability promise; not for hosts: the engine's own use across the crate boundary.**
//!
//! What `kessel-crdt` needs from the codec to write and load a checkpoint of structured roots:
//! the section types, their decoder and encoder, and the framing helpers. A host never
//! touches them: it writes `Engine::checkpoint_cut()`'s bytes and loads stores. Hidden from the
//! public API; it may change at any release.

#[cfg(feature = "unstable-history-archive")]
pub mod ceiling;
pub mod ckpt;
pub mod ckpt_stream;
pub mod ckpt_write;

/// Required feature bit 5, `STRUCTURED_ROOTS`:
/// the store's schema has a movable-list or map root, so its checkpoints carry structured
/// sections (record 1's section `0x10`, kinds `0x12` and `0x13`). Set from creation on every such
/// store and on every cut's header for one, so a reader without it refuses the store at record 0
/// (`MPCE-E560`), even one holding only log records. Bit 0 (`CHECKPOINT_LIST_MAP`, sections `0x03`,
/// kinds `0x02` and `0x03`) stays known and is never reused: no published build wrote it, and a
/// store carrying its old sections is refused, typed.
pub const STRUCTURED_ROOTS: u64 = 1 << 5;

/// The least `record_bytes` a document takes at `frame_bytes`: three frames and 4 KiB. A log
/// record that holds one update of at most `frame_bytes` grows, when its text is erased in the
/// worst pattern (every second character of one-byte text), to at most 2.5 times the frame plus
/// the record's own fields, so a record of that kind fits at or above this after any erase.
pub const fn least_record_bytes(frame_bytes: usize) -> usize {
    frame_bytes.saturating_mul(3).saturating_add(4096)
}

/// Whether `entry`, one record as a store hands it over, really is longer than
/// [`crate::codec::Limits::record_bytes`]: its header gives exactly `entry`'s length and its checksum is
/// right. `false` for a header that gives another length, for a record that fails its checksum and
/// for a history archive's record (it has a limit of its own). Read in place, one checksum pass,
/// nothing allocated; the header is read by the one reader every decode uses.
pub fn whole_record_over_limit(entry: &[u8], limits: &crate::codec::Limits) -> bool {
    if entry.len() <= limits.record_bytes {
        return false;
    }
    let room = limits.with_record_bytes(entry.len());
    let mut r = crate::codec::cursor::Reader::new(entry, 0);
    let Ok(f) = crate::codec::record::read_frame(entry, &mut r, 0, &room, false) else {
        return false;
    };
    #[cfg(feature = "unstable-history-archive")]
    if f.kind == crate::codec::record::KIND_ARCHIVE {
        return false;
    }
    f.body_start.saturating_add(f.len).saturating_add(4) == entry.len()
}
