//! Key material is wiped from memory on drop: hardening,
//! not a fix for a known exposure.
//!
//! **What is wiped.** `DigestKey`, `StoreSecret`, the store's checkpoint MAC key (`MacKey`), the
//! store's persistent-set root (`PsetRoot`) and the persistent sets' key (`PSetKey`) zero their
//! bytes in `Drop` through the `zeroize` crate, and so does every clone
//! of them (a `Config`'s, a graph's, a fork's, a hasher's). The key-bearing locals are wiped when
//! they go out of scope: the HKDF PRKs of the MAC key and of the store secret's check value, and
//! the tags the MAC key, the root and the set key are cut from.
//!
//! **What is overwritten, best effort.** The store MAC key's prepared HMAC state:
//! `MacKey` caches HMAC-SHA-256's inner and outer midstates keyed by the MAC key,
//! so that every record MAC and link starts from a copy. The cached midstates can MAC under the
//! key, so they are key-equivalent in memory. The key bytes are wiped on drop; the midstates are
//! overwritten with the zero key's on drop, best effort (no unsafe, no volatile write, and hmac
//! 0.12 offers no zeroize).
//!
//! **What is not wiped.**
//! - The HMAC states of keyed digests (pre-keyed and transient) are not yet wiped at the pinned
//!   hmac/sha2 versions (hmac 0.12.1 and sha2 0.10.9 offer no zeroize feature, and their fields
//!   are private): the graph's pre-keyed `Keyed` and the copy each digest starts from, every copy
//!   of the MAC key's prepared state that a MAC or link starts from, and every HMAC keyed with the
//!   digest key, the store secret, a PRK or the MAC key. They don't hold the key's bytes, but
//!   their inner and outer states compute the MAC, so they are key-equivalent.
//! - SipHash's per-call state on the stack (`graph::pset`'s `sip24`): the hot path, and the set
//!   key only shapes the sets' trees and hashes (no forging power).
//! - Copies Rust leaves behind when it moves a value or spills a register, and the hash
//!   functions' stack frames.
//! - The caller's own array passed to `from_bytes`, and the host's own copies (the `Config` it
//!   keeps, its store metadata).
//!
//! **The rows.** Reading freed memory is undefined behaviour, so no row reads a dropped key.
//! Instead:
//! - each type's `ZeroizeOnDrop` bound is asserted when the crate compiles (below), and a test-only
//!   bug takes `DigestKey`'s away, so the crate fails to build here (E0277,
//!   "DigestKey: ZeroizeOnDrop");
//! - each type's `wipe`, the one routine its `Drop` runs, zeroes a live value (the tests below);
//! - no `Debug` shows key bytes (`engine_redact_tests`).

/// Builds only when `T` is `ZeroizeOnDrop`.
const fn zeroize_on_drop<T: zeroize::ZeroizeOnDrop>() {}

// The compile-time bound: every key-bearing type wipes itself on drop.
const _: () = {
    zeroize_on_drop::<crate::admit::DigestKey>();
    zeroize_on_drop::<crate::admit::StoreSecret>();
    zeroize_on_drop::<crate::graph::digest::MacKey>();
    zeroize_on_drop::<crate::graph::digest::PsetRoot>();
    zeroize_on_drop::<crate::graph::pset::PSetKey>();
    // the PRKs and tags (`tag_wiped`)
    zeroize_on_drop::<zeroize::Zeroizing<[u8; 32]>>();
};
