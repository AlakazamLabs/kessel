//! **No stability promise; not for hosts: the engine's own use across the crate boundary.**
//!
//! What `kessel-crdt` needs from the codec to write and load a checkpoint of structured roots:
//! the section types, their decoder and encoder, and the framing helpers. A host never
//! touches them: it writes `Engine::checkpoint_cut()`'s bytes and loads stores. Hidden from the
//! public API; it may change at any release.

pub mod ckpt;
pub mod ckpt_stream;
pub mod ckpt_write;
