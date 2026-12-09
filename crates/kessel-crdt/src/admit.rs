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
    /// The key's bytes: the ONE door to them.
    /// A new
    /// caller fails that row until it is documented there.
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

    /// The key's 32 bytes written into `out`: their ONE serialization,
    /// for the easy path's `Keys::to_bytes`, whose `KeyBytes` wipes on drop.
    #[cfg(feature = "opt-easy")]
    pub(crate) fn write_to(&self, out: &mut [u8; 32]) {
        out.copy_from_slice(self.raw());
    }

    /// Whether the key protects nothing ([`weak_key`]). The check runs here, so the bytes don't
    /// leave this module.
    #[cfg(feature = "opt-easy")]
    pub(crate) fn is_weak(&self) -> bool {
        weak_key(&self.0)
    }

    /// An agent id derived from the key: the first 8 bytes
    /// of HMAC-SHA-256(key, `label`), little-endian, onto `2..=2^53 - 1` ([`agent_value`]), so
    /// never 0 and never the reserved import agent 1. Only the id leaves this module.
    #[cfg(feature = "opt-easy")]
    pub(crate) fn derive_agent(&self, label: &[u8]) -> u64 {
        use hmac::{Hmac, Mac};
        let mut m = <Hmac<sha2::Sha256> as Mac>::new_from_slice(&self.0)
            .unwrap_or_else(|_| <Hmac<sha2::Sha256> as Mac>::new(&Default::default()));
        m.update(label);
        let out = m.finalize().into_bytes();
        let mut x = [0u8; 8];
        x.copy_from_slice(&out[..8]);
        agent_value(u64::from_le_bytes(x))
    }
}

/// An agent id's value from 8 bytes of an HMAC: onto `2..=2^53 - 1` (never 0, never the import
/// agent 1).
#[cfg(feature = "opt-easy")]
pub(crate) fn agent_value(x: u64) -> u64 {
    x % (crate::codec::id::MAX_JS_SAFE - 1) + 2
}

/// The engine's own test keys that aren't one byte repeated (the redaction rows' keys,
/// `engine_redact_tests.rs`); every other test key the engine uses is one byte repeated.
#[cfg(feature = "opt-easy")]
pub(crate) const KNOWN_TEST_KEYS: [[u8; 32]; 2] = [test_pattern(61), test_pattern(149)];

/// `engine_redact_tests.rs`'s `pattern`.
#[cfg(feature = "opt-easy")]
const fn test_pattern(seed: u32) -> [u8; 32] {
    let mut k = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        k[i] = ((seed + i as u32 * 73) % 223 + 17) as u8;
        i += 1;
    }
    k
}

/// A key that protects nothing: all zeros, one byte repeated, or a known test key.
#[cfg(feature = "opt-easy")]
fn weak_key(k: &[u8; 32]) -> bool {
    k.iter().all(|&x| x == k[0]) || KNOWN_TEST_KEYS.contains(k)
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

    /// Whether the secret protects nothing ([`weak_key`]).
    #[cfg(feature = "opt-easy")]
    pub(crate) fn is_weak(&self) -> bool {
        weak_key(&self.0)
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
