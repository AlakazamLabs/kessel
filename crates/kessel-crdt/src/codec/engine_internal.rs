//! **No stability promise; not for hosts: the engine's own use across the crate boundary.**
//!
//! What `kessel-crdt` needs from the codec to write and load a checkpoint of structured roots:
//! the section types, their decoder and encoder, and the framing helpers. A host never
//! touches them: it writes `Engine::checkpoint_cut()`'s bytes and loads stores. Hidden from the
//! public API; it may change at any release.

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
