//! The keyed per-change digests: HMAC-SHA-256 under the document's key, 32 bytes each.
//!
//! These are the graph's only hashes. Each change
//! keeps two, both under the document's key ([`DigestKey`], an input the engine never
//! persists):
//! - the **structure digest**: the change's identity, length, lamport and parents only. No
//!   content bytes and no hash of content go into it, so it is metadata, and a purge keeps it:
//!   a resend of a purged change with other parents or another lamport is still caught.
//! - the **content digest**: the structure fields plus the payload. A purge erases it with
//!   the content, and a resend of a purged change is then accepted as known if its
//!   structure matches (never re-admitted).
//!
//! Keyed, so a short secret in a change can't be recovered from a stored digest by brute
//! force. The inputs are fixed, length-prefixed encodings, with a different
//! domain tag for each digest, so neither can be mistaken for the other.

use hmac::{Hmac, Mac};
use sha2::Sha256;

pub(crate) use crate::admit::DigestKey;

use super::{DecodedRun, RawId};

/// Digest domain separator: a change's structure digest (frozen format bytes).
pub(crate) const DIGEST_DOMAIN_CHANGE_STRUCTURE: &[u8] = b"kessel-crdt/change-structure/v1";
/// Digest domain separator: a change's content digest (frozen format bytes).
pub(crate) const DIGEST_DOMAIN_CHANGE_CONTENT: &[u8] = b"kessel-crdt/change-content/v1";
/// Digest domain separator: the store's digest-key check value (frozen format bytes).
pub(crate) const DIGEST_DOMAIN_STORE_KEY_CHECK: &[u8] = b"kessel-crdt/store-key-check/v1";
/// Digest domain separator: the checkpoint MAC key's HKDF info (frozen format bytes).
pub(crate) const DIGEST_DOMAIN_CHECKPOINT_MAC: &[u8] = b"kessel-crdt/checkpoint-mac/v1";

fn keyed(key: &DigestKey) -> Hmac<Sha256> {
    // HMAC accepts keys of every length, so this can't fail; the fallback keeps it panic-free
    <Hmac<Sha256> as Mac>::new_from_slice(key.raw())
        .unwrap_or_else(|_| <Hmac<Sha256> as Mac>::new(&Default::default()))
}

/// The document's key with HMAC's key schedule done (its inner and outer padded blocks
/// absorbed): each digest starts from a copy, which is the same MAC as keying from the bytes
/// every time, two compressions fewer. The graph keeps one; it holds key material, so `Debug`
/// shows none.
#[derive(Clone)]
pub(crate) struct Keyed(Hmac<Sha256>);

impl Keyed {
    pub(crate) fn new(key: &DigestKey) -> Keyed {
        planted_cache(|| Keyed(keyed(key)))
    }
}

/// `make`'s key.
fn planted_cache(make: impl FnOnce() -> Keyed) -> Keyed {
    make()
}

impl std::fmt::Debug for Keyed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Keyed(..)")
    }
}

fn mac(
    key: &DigestKey,
    domain: &[u8],
    agent: u64,
    start: u64,
    len: u64,
    lamport: u64,
    parents: &[RawId],
) -> Hmac<Sha256> {
    mac_from(keyed(key), domain, agent, start, len, lamport, parents)
}

fn mac_from(
    mut m: Hmac<Sha256>,
    domain: &[u8],
    agent: u64,
    start: u64,
    len: u64,
    lamport: u64,
    parents: &[RawId],
) -> Hmac<Sha256> {
    m.update(&(domain.len() as u64).to_le_bytes());
    m.update(domain);
    for v in [agent, start, len, lamport, parents.len() as u64] {
        m.update(&v.to_le_bytes());
    }
    for p in parents {
        m.update(&p.agent.to_le_bytes());
        m.update(&p.seq.to_le_bytes());
    }
    m
}

/// The structure digest from a change's fields: no payload argument, so no content can reach it.
pub(crate) fn structure_digest(
    key: &DigestKey,
    agent: u64,
    start: u64,
    len: u64,
    lamport: u64,
    parents: &[RawId],
) -> [u8; 32] {
    mac(
        key,
        DIGEST_DOMAIN_CHANGE_STRUCTURE,
        agent,
        start,
        len,
        lamport,
        parents,
    )
    .finalize()
    .into_bytes()
    .into()
}

/// The content digest: the structure fields and the payload.
pub(crate) fn content_digest(key: &DigestKey, run: &DecodedRun) -> [u8; 32] {
    let mut m = mac(
        key,
        DIGEST_DOMAIN_CHANGE_CONTENT,
        run.agent,
        run.start,
        run.len,
        run.lamport,
        &run.parents,
    );
    let payload = run.payload.as_deref().unwrap_or_default();
    m.update(&(payload.len() as u64).to_le_bytes());
    m.update(payload);
    m.finalize().into_bytes().into()
}

/// A run's structure digest.
pub(crate) fn run_structure(key: &DigestKey, run: &DecodedRun) -> [u8; 32] {
    structure_digest(
        key,
        run.agent,
        run.start,
        run.len,
        run.lamport,
        &run.parents,
    )
}

/// [`run_structure`] from the prepared key.
pub(crate) fn run_structure_keyed(k: &Keyed, run: &DecodedRun) -> [u8; 32] {
    mac_from(
        k.0.clone(),
        DIGEST_DOMAIN_CHANGE_STRUCTURE,
        run.agent,
        run.start,
        run.len,
        run.lamport,
        &run.parents,
    )
    .finalize()
    .into_bytes()
    .into()
}

/// [`content_digest`] from the prepared key.
pub(crate) fn content_digest_keyed(k: &Keyed, run: &DecodedRun) -> [u8; 32] {
    let mut m = mac_from(
        k.0.clone(),
        DIGEST_DOMAIN_CHANGE_CONTENT,
        run.agent,
        run.start,
        run.len,
        run.lamport,
        &run.parents,
    );
    let payload = run.payload.as_deref().unwrap_or_default();
    m.update(&(payload.len() as u64).to_le_bytes());
    m.update(payload);
    m.finalize().into_bytes().into()
}

/// [`content_digest_keyed`] from a run's fields and its payload, with no `DecodedRun` built.
pub(crate) fn content_digest_parts(
    k: &Keyed,
    agent: u64,
    start: u64,
    len: u64,
    lamport: u64,
    parents: &[RawId],
    payload: &[u8],
) -> [u8; 32] {
    let mut m = mac_from(
        k.0.clone(),
        DIGEST_DOMAIN_CHANGE_CONTENT,
        agent,
        start,
        len,
        lamport,
        parents,
    );
    m.update(&(payload.len() as u64).to_le_bytes());
    m.update(payload);
    m.finalize().into_bytes().into()
}

/// The store header's key check value: HMAC-SHA-256 under
/// the document's key over a fixed, length-prefixed label, the same construction as the
/// change digests with its own domain tag. It takes no content and no store data, so it holds
/// none: it tells only whether a load's key is the key the store was written under.
pub(crate) fn key_check(key: &DigestKey) -> [u8; 32] {
    key_check_mac(key).finalize().into_bytes().into()
}

/// Whether `check` is `key`'s check value (compared in constant time).
pub(crate) fn key_check_ok(key: &DigestKey, check: &[u8; 32]) -> bool {
    key_check_mac(key).verify_slice(check).is_ok()
}

/// The store's checkpoint MAC key ([`checkpoint_mac_key_of`]): key material, wiped from memory on
/// drop, every clone included; its `Debug` prints none of it.
///
/// Every MAC and link under the key starts from a copy of that
/// state ([`MacKeyed`]): the same MAC as keying from the bytes on each call, two SHA-256
/// compressions fewer. The cached state can MAC under the key, so it is key-equivalent in memory.
/// The bytes are wiped on drop; the state is overwritten with the zero key's on drop, best effort
/// (no unsafe, no volatile write, and hmac 0.12 offers no zeroize). There is no `Deref` to the
/// bytes: a caller takes the prepared key, and the bytes are reachable only in tests
/// (`raw_for_tests`).
#[derive(Clone)]
pub(crate) struct MacKey {
    bytes: [u8; 32],
    state: Box<Hmac<Sha256>>,
}

impl MacKey {
    /// `bytes` with HMAC's state keyed by them once.
    fn new(bytes: [u8; 32]) -> MacKey {
        MacKey {
            state: mac_state(&bytes),
            bytes,
        }
    }

    /// Zero the key's bytes and overwrite its prepared state with the zero key's (what `Drop`
    /// does; the rows call it on a live key). The bytes' wipe is the `zeroize` crate's; the state's
    /// overwrite is best effort (an ordinary write the compiler may keep or not: no unsafe, no
    /// volatile write, and hmac 0.12 offers no zeroize).
    pub(crate) fn wipe(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.bytes);
        // a test-only bug, planted: the state is left as it was
        if !false {
            *self.state = <Hmac<Sha256> as Mac>::new(&Default::default());
            let _ = std::hint::black_box(&*self.state);
        }
    }
}

impl Drop for MacKey {
    fn drop(&mut self) {
        self.wipe();
    }
}

impl zeroize::ZeroizeOnDrop for MacKey {}

impl std::fmt::Debug for MacKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MacKey(..)")
    }
}

/// A store MAC key the MAC and link functions take: raw bytes (HMAC keyed from them on every call,
/// the old path, kept as the tests' reference) or a [`MacKey`] (its state prepared once, K3).
pub(crate) trait MacKeyed {
    /// HMAC-SHA-256 keyed by this key, ready for its input.
    fn hmac(&self) -> Hmac<Sha256>;
}

impl MacKeyed for [u8; 32] {
    fn hmac(&self) -> Hmac<Sha256> {
        raw_keyed(self)
    }
}

impl MacKeyed for MacKey {
    fn hmac(&self) -> Hmac<Sha256> {
        (*self.state).clone()
    }
}

/// HMAC's state keyed by `bytes`, boxed. A test-only plant (never shipped) returns instead the
/// first state this thread prepared, for every later key: a prepared state cached past its store,
/// which only stores under distinct keys can tell.
fn mac_state(bytes: &[u8; 32]) -> Box<Hmac<Sha256>> {
    Box::new(raw_keyed(bytes))
}

/// An HMAC's tag that is key material (an HKDF PRK or output), moved into an array wiped on drop;
/// the tag's own copy is zeroed before it drops.
fn tag_wiped(m: Hmac<Sha256>) -> zeroize::Zeroizing<[u8; 32]> {
    let mut tag = m.finalize().into_bytes();
    let mut out = zeroize::Zeroizing::new([0u8; 32]);
    out.copy_from_slice(&tag);
    zeroize::Zeroize::zeroize(tag.as_mut_slice());
    out
}

/// The store's checkpoint MAC key: HKDF-SHA-256 (RFC 5869) with the
/// store secret as salt, the document's digest key as input keying material
/// and `kessel-crdt/checkpoint-mac/v1` as info, one 32-byte block. Planted `under_doc_key`: the secret
/// left out (every store of the document then shares the key). The PRK and the key are wiped from
/// memory on drop; HMAC's own states are not (hmac 0.12 / sha2 0.10 offer no zeroize), and the
/// key's prepared state is overwritten on drop, best effort ([`MacKey`]).
pub(crate) fn checkpoint_mac_key_of(
    doc: &DigestKey,
    secret: &crate::admit::StoreSecret,
    under_doc_key: bool,
) -> MacKey {
    let salt: &[u8] = if under_doc_key { &[] } else { &secret.0 };
    // extract: PRK = HMAC(salt, IKM); expand: T(1) = HMAC(PRK, info ‖ 0x01)
    let mut x = <Hmac<Sha256> as Mac>::new_from_slice(salt)
        .unwrap_or_else(|_| <Hmac<Sha256> as Mac>::new(&Default::default()));
    x.update(doc.raw());
    let prk = tag_wiped(x);
    let mut e = <Hmac<Sha256> as Mac>::new_from_slice(prk.as_slice())
        .unwrap_or_else(|_| <Hmac<Sha256> as Mac>::new(&Default::default()));
    e.update(DIGEST_DOMAIN_CHECKPOINT_MAC);
    e.update(&[1]);
    MacKey::new(*tag_wiped(e))
}

/// The store secret's check value, in the store's header: HKDF-SHA-256 as
/// [`checkpoint_mac_key`], under its own info, so it is one-way, reveals nothing about the secret
/// and is no use as the MAC key. It tells a load under another secret from the first record.
pub(crate) fn secret_check(doc: &DigestKey, secret: &crate::admit::StoreSecret) -> [u8; 32] {
    let mut x = <Hmac<Sha256> as Mac>::new_from_slice(&secret.0)
        .unwrap_or_else(|_| <Hmac<Sha256> as Mac>::new(&Default::default()));
    x.update(doc.raw());
    let prk = tag_wiped(x);
    let mut e = <Hmac<Sha256> as Mac>::new_from_slice(prk.as_slice())
        .unwrap_or_else(|_| <Hmac<Sha256> as Mac>::new(&Default::default()));
    e.update(DIGEST_DOMAIN_STORE_SECRET_CHECK);
    e.update(&[1]);
    e.finalize().into_bytes().into()
}

/// The store's persistent-set root: HMAC-SHA-256 under the
/// host's store secret over `kessel-crdt/pset-root/v1`. The store holds this, never the secret: it makes
/// set keys ([`pset_key_of`]) and nothing else (no MAC key, no check value). Key material, wiped
/// from memory on drop, every clone included; its `Debug` prints none of it.
#[derive(Clone)]
pub(crate) struct PsetRoot([u8; 32]);

impl PsetRoot {
    /// Zero the root's bytes (what `Drop` does; the rows call it on a live root).
    pub(crate) fn wipe(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.0);
    }
}

impl Drop for PsetRoot {
    fn drop(&mut self) {
        self.wipe();
    }
}

impl zeroize::ZeroizeOnDrop for PsetRoot {}

impl std::fmt::Debug for PsetRoot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PsetRoot(..)")
    }
}

/// Digest domain separator: the pset root key (frozen format bytes).
pub(crate) const DIGEST_DOMAIN_PSET_ROOT: &[u8] = b"kessel-crdt/pset-root/v1";

/// The store's [`PsetRoot`] under its secret.
pub(crate) fn pset_root_of(secret: &crate::admit::StoreSecret) -> PsetRoot {
    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(&secret.0)
        .unwrap_or_else(|_| <Hmac<Sha256> as Mac>::new(&Default::default()));
    m.update(DIGEST_DOMAIN_PSET_ROOT);
    PsetRoot(*tag_wiped(m))
}

/// A replica's persistent-set key: HMAC-SHA-256 under the store's
/// root over its nonce, the first 16 bytes as two little-endian words. In memory only: no byte
/// written or sent depends on it.
pub(crate) fn pset_key_of(root: &PsetRoot, nonce: &[u8; 16]) -> super::pset::PSetKey {
    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(&root.0)
        .unwrap_or_else(|_| <Hmac<Sha256> as Mac>::new(&Default::default()));
    m.update(nonce);
    let tag = tag_wiped(m);
    let mut half = zeroize::Zeroizing::new([0u8; 16]);
    half.copy_from_slice(&tag[..16]);
    super::pset::PSetKey::from_le_bytes(&half)
}

/// Whether `check` is the secret's check value (compared in constant time).
pub(crate) fn secret_check_ok(
    doc: &DigestKey,
    secret: &crate::admit::StoreSecret,
    check: &[u8; 32],
) -> bool {
    let want = secret_check(doc, secret);
    want.iter()
        .zip(check.iter())
        .fold(0u8, |d, (a, b)| d | (a ^ b))
        == 0
}

/// HMAC-SHA-256 keyed by the store MAC key's raw bytes: HMAC's key schedule run on every call
/// (the key's inner and outer padded blocks absorbed, two SHA-256 compressions). Test builds count
/// each call ([`raw_keyings`]).
fn raw_keyed(key: &[u8; 32]) -> Hmac<Sha256> {
    <Hmac<Sha256> as Mac>::new_from_slice(key)
        .unwrap_or_else(|_| <Hmac<Sha256> as Mac>::new(&Default::default()))
}

pub(crate) fn checkpoint_mac_linked<K: MacKeyed + ?Sized>(
    key: &K,
    covered: &[u8],
    link: Option<&[u8; 32]>,
) -> [u8; 32] {
    let mut m = key.hmac();
    m.update(covered);
    if let Some(l) = link {
        m.update(l);
    }
    m.finalize().into_bytes().into()
}

/// Whether `mac` is [`checkpoint_mac_linked`] of `covered` and `link` under `key` (constant time).
pub(crate) fn checkpoint_mac_linked_ok<K: MacKeyed + ?Sized>(
    key: &K,
    covered: &[u8],
    link: Option<&[u8; 32]>,
    mac: &[u8],
) -> bool {
    let mut m = key.hmac();
    m.update(covered);
    if let Some(l) = link {
        m.update(l);
    }
    m.verify_slice(mac).is_ok()
}

/// The bytes [`checkpoint_mac_linked_ok_polled`] gives its MAC between two polls.
pub(crate) const MAC_POLL_BYTES: usize = 64 * 1_024;

/// [`checkpoint_mac_linked_ok`] with `poll` called before each [`MAC_POLL_BYTES`] chunk of
/// `covered` (its refusal returned as it is): one HMAC fed the same bytes in the same order, so
/// the same answer.
pub(crate) fn checkpoint_mac_linked_ok_polled<K: MacKeyed + ?Sized>(
    key: &K,
    covered: &[u8],
    link: Option<&[u8; 32]>,
    mac: &[u8],
    poll: &mut dyn FnMut() -> Result<(), crate::refusal::Refusal>,
) -> Result<bool, crate::refusal::Refusal> {
    let mut m = key.hmac();
    for piece in covered.chunks(MAC_POLL_BYTES) {
        poll()?;
        m.update(piece);
    }
    if let Some(l) = link {
        m.update(l);
    }
    Ok(m.verify_slice(mac).is_ok())
}

pub(crate) fn store_link0<K: MacKeyed + ?Sized>(key: &K, record0: &[u8]) -> [u8; 32] {
    let mut m = key.hmac();
    m.update(DIGEST_DOMAIN_LINK);
    m.update(record0);
    m.finalize().into_bytes().into()
}

/// The cut generation's tag (store header extension tag 1, [`GEN_TAG`]):
/// HMAC-SHA-256 under the store's MAC key over `kessel-crdt/cut-generation/v1`, the record 0 the
/// checkpoint's store is made from (its bytes as stored, with any earlier generation's tag) and
/// the checkpoint's apply position as a u64, little-endian, truncated to its first 16 bytes. A
/// checkpoint's record 0 carries it, so its link 0, and every MAC of the store it opens, differ
/// from the earlier generation's: a record that generation sealed never verifies in this one.
pub(crate) fn store_gen_tag<K: MacKeyed + ?Sized>(key: &K, record0: &[u8], at: u64) -> [u8; 16] {
    let mut m = key.hmac();
    m.update(GEN);
    m.update(record0);
    m.update(&at.to_le_bytes());
    let full: [u8; 32] = m.finalize().into_bytes().into();
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[..16]);
    out
}

pub(crate) const GEN_TAG: u64 = 1;

/// Digest domain separator: the history archive's anchor (frozen format bytes; fed raw, as
/// the other labels under the store's MAC key).
#[cfg(feature = "unstable-history-archive")]
pub(crate) const DIGEST_DOMAIN_ARCHIVE_ANCHOR: &[u8] = b"kessel-crdt/archive-anchor/v1";
/// Digest domain separator: a history archive record's own MAC, one for every subtype (frozen
/// format bytes; fed raw, as [`DIGEST_DOMAIN_ARCHIVE_ANCHOR`]).
#[cfg(feature = "unstable-history-archive")]
pub(crate) const DIGEST_DOMAIN_ARCHIVE_RECORD: &[u8] = b"kessel-crdt/archive-record/v1";

#[cfg(feature = "unstable-history-archive")]
fn first16(m: Hmac<Sha256>) -> [u8; 16] {
    let full: [u8; 32] = m.finalize().into_bytes().into();
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[..16]);
    out
}

/// A history archive record's own MAC (`rmac_i`): HMAC-SHA-256 under the store's MAC key over
/// `kessel-crdt/archive-record/v1` (raw), the store's key check, secret check and nonce, then the
/// record's bytes from its magic up to the MAC (`covered`: its index is inside); truncated to its
/// first 16 bytes. It names no other record, so rewriting one leaves its neighbours' MACs alone.
#[cfg(feature = "unstable-history-archive")]
pub(crate) fn archive_record_mac<K: MacKeyed + ?Sized>(
    key: &K,
    key_check: &[u8; 32],
    secret_check: &[u8; 32],
    nonce: &[u8; 16],
    covered: &[u8],
) -> [u8; 16] {
    let mut m = key.hmac();
    m.update(DIGEST_DOMAIN_ARCHIVE_RECORD);
    m.update(key_check);
    m.update(secret_check);
    m.update(nonce);
    m.update(covered);
    first16(m)
}

/// One step of the archive's running anchor chain (`chain_i`): HMAC-SHA-256 under the store's MAC
/// key over `kessel-crdt/archive-anchor/v1` (raw), the chain before record `i` (16 zero bytes
/// before the first) and that record's MAC; truncated to its first 16 bytes. The anchor is the
/// last record's, so a cut steps it once per record it adds and reads no archive.
#[cfg(feature = "unstable-history-archive")]
pub(crate) fn archive_chain_next<K: MacKeyed + ?Sized>(
    key: &K,
    prev: &[u8; 16],
    record_mac: &[u8; 16],
) -> [u8; 16] {
    let mut m = key.hmac();
    m.update(DIGEST_DOMAIN_ARCHIVE_ANCHOR);
    m.update(prev);
    m.update(record_mac);
    first16(m)
}

/// Link `j ≥ 1` from link `j − 1`: HMAC-SHA-256 under the store's MAC key over `prev` and `j` as a
/// u64, little-endian. It depends on record 0 and the index only, never on another record.
pub(crate) fn store_link_next<K: MacKeyed + ?Sized>(key: &K, prev: &[u8; 32], j: u64) -> [u8; 32] {
    let mut m = key.hmac();
    m.update(prev);
    m.update(&j.to_le_bytes());
    m.finalize().into_bytes().into()
}

/// A stamped log record's or S record's MAC (`MAC_j`): HMAC-SHA-256 under the store's MAC key over
/// every byte of the record before the MAC, then `link` (`link_{j−1}`) when it is given,
/// truncated to its first 16 bytes.
pub(crate) fn record_mac<K: MacKeyed + ?Sized>(
    key: &K,
    covered: &[u8],
    link: Option<&[u8; 32]>,
) -> [u8; 16] {
    let full = checkpoint_mac_linked(key, covered, link);
    let mut out = [0u8; 16];
    for (o, b) in out.iter_mut().zip(full.iter()) {
        *o = *b;
    }
    out
}

/// Whether `mac` is [`record_mac`] of `covered` and `link` under `key` (constant time over its 16
/// bytes; any other length is not).
pub(crate) fn record_mac_ok<K: MacKeyed + ?Sized>(
    key: &K,
    covered: &[u8],
    link: Option<&[u8; 32]>,
    mac: &[u8],
) -> bool {
    let want = record_mac(key, covered, link);
    mac.len() == want.len()
        && want
            .iter()
            .zip(mac.iter())
            .fold(0u8, |d, (a, b)| d | (a ^ b))
            == 0
}

/// Digest domain separator: a record MAC chain link (frozen format bytes).
pub(crate) const DIGEST_DOMAIN_LINK: &[u8] = b"kessel-crdt/record-link/v1";
pub(crate) const GEN: &[u8] = b"kessel-crdt/cut-generation/v1";

fn key_check_mac(key: &DigestKey) -> Hmac<Sha256> {
    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(key.raw())
        .unwrap_or_else(|_| <Hmac<Sha256> as Mac>::new(&Default::default()));
    m.update(&(DIGEST_DOMAIN_STORE_KEY_CHECK.len() as u64).to_le_bytes());
    m.update(DIGEST_DOMAIN_STORE_KEY_CHECK);
    m
}

/// Digest domain separator: the store secret's check value (frozen format bytes).
pub(crate) const DIGEST_DOMAIN_STORE_SECRET_CHECK: &[u8] = b"kessel-crdt/store-secret-check/v1";
/// Digest domain separator: a compacted prefix's structure chain (frozen format bytes).
pub(crate) const DIGEST_DOMAIN_PREFIX_STRUCTURE: &[u8] = b"kessel-crdt/prefix-structure/v1";
/// Digest domain separator: a compacted prefix's content chain (frozen format bytes).
pub(crate) const DIGEST_DOMAIN_PREFIX_CONTENT: &[u8] = b"kessel-crdt/prefix-content/v1";

/// One link of an agent's keyed prefix digest, the chain
/// over its compacted changes in seq order (`compact.rs`). `content`: the content chain
/// (`false`: the structure chain). Starts from 32 zero bytes. Like the change digests, keyed
/// (HMAC-SHA-256 under the document's key) and domain-separated, so it confirms nothing to
/// whoever lacks the key.
pub(crate) fn prefix_link(
    k: &Keyed,
    content: bool,
    agent: u64,
    prev: &[u8; 32],
    change: &[u8; 32],
) -> [u8; 32] {
    let domain = if content {
        DIGEST_DOMAIN_PREFIX_CONTENT
    } else {
        DIGEST_DOMAIN_PREFIX_STRUCTURE
    };
    let mut m = k.0.clone();
    m.update(&(domain.len() as u64).to_le_bytes());
    m.update(domain);
    m.update(&agent.to_le_bytes());
    m.update(prev);
    m.update(change);
    m.finalize().into_bytes().into()
}
