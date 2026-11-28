//! Admission of untrusted updates.
//!
//! The flow is a type-state: `Engine::check_update(Untrusted, Admission) -> Checked`, then
//! `Engine::apply(Checked) -> Change`. Nothing applies bytes that weren't checked, and no
//! path checks less: a host's own relays and its stored records pass the same
//! decoder and the same graph checks as a client's update. Only the ownership rule differs.
//!
//! The admission types (`Admission`, `Checked`) are public only with the `unstable-multi-writer`
//! feature: Unstable and not covered by any compatibility promise. Not for updates from parties
//! you don't trust: its admission cost isn't bounded in this release. The
//! key types below (`DigestKey`, `StoreSecret`, `StoreNonce`) are in every build.

#[cfg(feature = "unstable-multi-writer")]
use crate::{AgentId, ApplyPos, IdRun};

/// The document's equivocation-digest key: 32 bytes of HMAC-SHA-256 key.
///
/// **An input, never stored by the engine.** The host generates it
/// once per document, keeps it in its store's document metadata, and passes it in
/// [`crate::api::Config::digest_key`] on every `Engine::new` and `Engine::load`. The engine
/// keeps it in memory only, never writes it to a record, an update or a log, and never prints
/// it (`Debug` shows `DigestKey(..)`). It isn't content, so a purge leaves it alone; deleting
/// the document deletes it with the host's metadata. With the same key after a restart,
/// equivocation detection survives the restart; with another key, the load is refused at record 0
/// (`MPCE-E571 store_keys_wrong`).
///
/// Key material is wiped from memory on drop: `Drop` zeroes the 32
/// bytes through the `zeroize` crate, every clone included. What that does and doesn't cover:
/// `crate::key_zeroize`.
///
/// Its bytes are private to this module: `DigestKey::raw` (crate-private) is the one door, and
/// every caller is a documented derivation (the row
/// `raw_door_callers_are_the_documented_ones` lists them, by file and function).
#[derive(Clone)]
pub struct DigestKey([u8; 32]);

impl DigestKey {
    /// The key's bytes: the ONE door to them. Its callers, all in
    /// `graph/digest.rs` and `store/mod.rs`: the change digests' HMAC key (`keyed`), the store key
    /// check (`key_check_mac`), the checkpoint MAC key's and the secret check's HKDF input
    /// (`checkpoint_mac_key_of`, `secret_check`), and the nonce's guard (`checked_nonce`, a
    /// comparison). A new caller fails that row until it is documented there.
    pub(crate) fn raw(&self) -> &[u8; 32] {
        &self.0
    }

    /// Zero the key's bytes (what `Drop` does; the rows call it on a live key).
    pub(crate) fn wipe(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.0);
    }
}

impl Drop for DigestKey {
    fn drop(&mut self) {
        self.wipe();
    }
}

/// Key material is zeroed on drop (via `zeroize`), clones included.
impl zeroize::ZeroizeOnDrop for DigestKey {}

impl DigestKey {
    /// The key from its bytes (the host's per-document secret).
    pub const fn from_bytes(bytes: [u8; 32]) -> DigestKey {
        DigestKey(bytes)
    }
}

/// A per-store secret: the host generates it once per **store** (not
/// per document), keeps it outside the store, never sends it anywhere (not over sync,
/// not in a snapshot or an export) and passes it in on every `new` and `load` of that store.
/// With the document's [`DigestKey`] it derives the store's checkpoint MAC key, so a checkpoint
/// written by another store (another host's, a peer's, an import), even of the same document
/// under the same digest key, fails its MAC and never takes the trusting load path. A fork in
/// one store shares it. The engine never persists it, never puts it in a record, update or
/// log, and nothing in the engine serialises it; `Debug` prints `StoreSecret(..)`.
/// **Host rule:** never configure a digest key or a store secret received from another party.
/// Key material is wiped from memory on drop, as [`DigestKey`].
#[derive(Clone)]
pub struct StoreSecret(pub(crate) [u8; 32]);

impl StoreSecret {
    /// Zero the secret's bytes (what `Drop` does; the rows call it on a live secret).
    pub(crate) fn wipe(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.0);
    }
}

impl Drop for StoreSecret {
    fn drop(&mut self) {
        self.wipe();
    }
}

impl zeroize::ZeroizeOnDrop for StoreSecret {}

impl StoreSecret {
    /// The secret from its bytes (the host's own random 32 bytes).
    pub const fn from_bytes(bytes: [u8; 32]) -> StoreSecret {
        StoreSecret(bytes)
    }
}

/// A new store's nonce: 16 bytes **the host mints**, at
/// random, for each store it creates; record 0 of a stamped-log store carries it, so two stores
/// under the same digest key and secret have different link chains and a record of one never
/// verifies in the other. **The engine draws no randomness**: it takes the nonce from its caller,
/// in [`crate::api::Config::with_store_nonce`] for a new document and in
/// [`crate::api::Engine::fork`] for a fork, which may become a store of its own.
///
/// **Uniqueness per store is the host's duty**: one fresh nonce per store, never reused, never
/// one received from another party. The engine checks only that it isn't all zero, isn't
/// equal to the first 16 bytes of a key it comes with (the digest key, the store secret), and,
/// for a fork, isn't the parent's own nonce: `MPCE-E582 store_nonce_invalid`, nothing created. `Debug` prints `StoreNonce(..)`.
#[derive(Clone, Copy)]
pub struct StoreNonce(pub(crate) [u8; 16]);

impl StoreNonce {
    /// The nonce from its bytes (the host's own fresh random 16 bytes for this store).
    pub const fn from_bytes(bytes: [u8; 16]) -> StoreNonce {
        StoreNonce(bytes)
    }
}

impl std::fmt::Debug for StoreNonce {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StoreNonce(..)") // as the keys: never printed
    }
}

impl std::fmt::Debug for StoreSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StoreSecret(..)") // never print key material
    }
}

impl std::fmt::Debug for DigestKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DigestKey(..)") // never print key material
    }
}

/// Who may author what an update carries. Public only with the `unstable-multi-writer` feature:
/// Unstable and not covered by any compatibility promise. Not for updates from parties you don't
/// trust: its admission cost isn't bounded in this release.
#[cfg(feature = "unstable-multi-writer")]
pub use crate::admission::Admission;
#[cfg(not(feature = "unstable-multi-writer"))]
pub(crate) use crate::admission::Admission;

/// What an admitted update holds, reported **before** it is applied, so the host
/// can enforce its rules (ownership, rights, rates, budgets) and then apply or drop it.
///
/// The token is bound to the replica that checked it and to its apply position: applying it
/// to another replica is refused, and applying it after another change re-runs the graph
/// checks (not the decode) against the newer state. It is not `Clone`: it is applied at
/// most once.
///
/// Sealed: implemented only by this crate's types, so methods can be added later.
///
/// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not for
/// updates from parties you don't trust: its admission cost isn't bounded in this release.
#[cfg(feature = "unstable-multi-writer")]
pub trait Checked: Send + crate::sealed::Sealed {
    /// The agents that author **new** events in it (at most the connection's agent under
    /// [`Admission::Client`]), sorted. This is the "touched clients" set: the
    /// apply's per-agent work touches these agents only.
    fn authors(&self) -> &[AgentId];

    /// The new runs, per author: what the apply will add.
    fn new_runs(&self) -> &[IdRun];

    /// True when it only deletes (or carries nothing new): every new op is a text delete, a
    /// list delete or a map delete.
    fn delete_only(&self) -> bool;

    /// The work units this update costs, charged before it is applied.
    fn work_units(&self) -> u64;

    /// The apply position it was checked at.
    fn checked_at(&self) -> ApplyPos;
}
