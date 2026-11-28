//! A persistent ordered set of event ids (the fold's P key): a treap of
//! shared nodes, so a set handed to another run costs nothing and an insert copies only the nodes
//! on its path that another set still shares (none when this set holds them alone). The P key of
//! a run (`causal_plan`) is built on it: a fold's chain of merge-only runs grows ONE set in place,
//! where the materialized sets (`graph::set_key::content_run_set`) copied every predecessor's set,
//! quadratic in the chain.
//!
//! Each set carries its length and an order-free 128-bit hash of its elements, updated on every
//! new element, so two sets are told apart in O(1) unless they agree on both; then they are
//! compared element by element ([`PSet::same`]). The priorities and the element hash come from
//! one [`PHasher`] per computation, keyed by a [`PSetKey`] from the CALLER's secret (the engine
//! takes all randomness from its caller): HMAC-SHA-256 under the store's root, itself HMAC-SHA-256
//! under
//! the host's store secret (`kessel-crdt/pset-root/v1`), over the store nonce, truncated to 16 bytes
//! (`graph::digest::pset_key_of`). The nonce alone is public (record 0 carries it), so a
//! key from it would let anyone holding a store file craft colliding ids; the secret never
//! leaves the host, so no input can shape the tree or force a hash collision. The key changes
//! only the tree's shape and the hash's values, never a set's elements, a count, a verdict or a
//! byte written or sent, and it is held in memory only (wiped on drop).

use std::rc::Rc;

use super::RawId;

/// A tree node: an element, its priority, its subtrees.
#[derive(Clone)]
struct Node {
    key: RawId,
    prio: u64,
    left: Link,
    right: Link,
}

type Link = Option<Rc<Node>>;

/// The key of a replica's [`PHasher`]s: SipHash-2-4's two words, derived from the host's store
/// secret and the store's nonce (`graph::digest::pset_key_of`); from the nonce alone
/// only in a store with no secret, which only test and fuzz builds make ([`PSetKey::from_nonce`]).
/// Its `Debug` prints no key, so no state form or digest reads it. Key material: not `Copy`, and
/// wiped from memory on drop, every clone included.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct PSetKey(u64, u64);

impl Drop for PSetKey {
    fn drop(&mut self) {
        self.wipe();
    }
}

impl zeroize::ZeroizeOnDrop for PSetKey {}

impl std::fmt::Debug for PSetKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PSetKey(..)")
    }
}

impl PSetKey {
    /// A bare graph's key: fixed and public, until its store sets the
    /// replica's (`Store::sync_pset_key`). No graph an engine runs keeps it: a
    /// store syncs its graph's key as it makes it, and a restore takes the store's.
    pub(crate) const BARE: PSetKey = PSetKey(0x6261_7265_2d70_7365, 0x742d_6b65_792d_7631);

    /// The key from 16 bytes, two little-endian words.
    pub(crate) fn from_le_bytes(n: &[u8; 16]) -> PSetKey {
        let (a, b) = n.split_at(8);
        let w = |x: &[u8]| x.iter().rev().fold(0u64, |v, b| (v << 8) | u64::from(*b));
        PSetKey(w(a), w(b))
    }

    /// The key from a store nonce alone: a store with no secret (test and fuzz builds only: an
    /// engine refuses to make or load a store without one) and the fuzz rig.
    pub(crate) fn from_nonce(n: [u8; 16]) -> PSetKey {
        PSetKey::from_le_bytes(&n)
    }

    /// Zero both words (what `Drop` does; the rows call it on a live key).
    pub(crate) fn wipe(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.0);
        zeroize::Zeroize::zeroize(&mut self.1);
    }
}

/// A fixed key for the test rows (tests only).
pub(crate) const PLANT_KEY: PSetKey = PSetKey(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210);

/// The keyed priorities and element hashes of one computation: every set that shares nodes with
/// another must use the same one.
pub(crate) struct PHasher(PSetKey);

impl PHasher {
    /// The hasher of one computation, keyed by the caller's `key`.
    pub(crate) fn new(key: &PSetKey) -> PHasher {
        if false {
            return PHasher(PLANT_KEY);
        }
        PHasher(key.clone())
    }

    fn prio(&self, k: RawId) -> u64 {
        sip24(&self.0, 0, k)
    }

    fn elem(&self, k: RawId) -> u128 {
        let lo = sip24(&self.0, 1, k);
        let hi = sip24(&self.0, 2, k);
        (u128::from(hi) << 64) | u128::from(lo)
    }
}

/// SipHash-2-4 under `key` of the message `(tag, k.agent, k.seq)`, 17 bytes little-endian. Its
/// state `v` is not wiped (see [`PSetKey`]).
fn sip24(key: &PSetKey, tag: u8, k: RawId) -> u64 {
    let mut v = [
        key.0 ^ 0x736f_6d65_7073_6575,
        key.1 ^ 0x646f_7261_6e64_6f6d,
        key.0 ^ 0x6c79_6765_6e65_7261,
        key.1 ^ 0x7465_6462_7974_6573,
    ];
    fn round(v: &mut [u64; 4]) {
        v[0] = v[0].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(13) ^ v[0];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(17) ^ v[2];
        v[2] = v[2].rotate_left(32);
    }
    let compress = |m: u64, v: &mut [u64; 4]| {
        v[3] ^= m;
        round(v);
        round(v);
        v[0] ^= m;
    };
    // 17 bytes: tag, agent (8), seq (8); the last word holds the final byte and the length
    let m0 = u64::from(tag) | (k.agent << 8);
    let m1 = (k.agent >> 56) | (k.seq << 8);
    let m2 = (k.seq >> 56) | (17u64 << 56);
    compress(m0, &mut v);
    compress(m1, &mut v);
    compress(m2, &mut v);
    v[2] ^= 0xff;
    for _ in 0..4 {
        round(&mut v);
    }
    v[0] ^ v[1] ^ v[2] ^ v[3]
}

/// A set's signature: its length and its order-free hash.
pub(crate) type PSig = (u64, u128);

/// A persistent set of event ids: cloning shares it, inserting copies only shared nodes.
#[derive(Clone, Default)]
pub(crate) struct PSet {
    root: Link,
    len: u64,
    hash: u128,
}

impl PSet {
    /// How many elements.
    pub(crate) fn len(&self) -> u64 {
        self.len
    }

    /// Whether it holds `k`.
    pub(crate) fn contains(&self, k: RawId) -> bool {
        let mut at = self.root.as_deref();
        while let Some(n) = at {
            if k == n.key {
                return true;
            }
            at = if k < n.key {
                n.left.as_deref()
            } else {
                n.right.as_deref()
            };
        }
        false
    }

    /// Add `k`; whether it was new. A no-op insert copies nothing.
    pub(crate) fn insert(&mut self, h: &PHasher, k: RawId) -> bool {
        if self.contains(k) {
            return false;
        }
        insert_at(&mut self.root, k, h.prio(k));
        self.len += 1;
        self.hash = self.hash.wrapping_add(h.elem(k));
        true
    }

    /// Add every element of `other`.
    pub(crate) fn union_with(&mut self, h: &PHasher, other: &PSet) {
        if same_root(&self.root, &other.root) {
            return;
        }
        for k in other.iter() {
            self.insert(h, k);
        }
    }

    /// The elements in ascending order.
    pub(crate) fn iter(&self) -> Iter<'_> {
        let mut it = Iter { stack: Vec::new() };
        it.descend(self.root.as_deref());
        it
    }

    /// One past the highest seq it holds of `agent` (0: none of its events).
    pub(crate) fn top_in(&self, agent: u64) -> u64 {
        let probe = RawId::new(agent, u64::MAX);
        let mut best: Option<RawId> = None;
        let mut at = self.root.as_deref();
        while let Some(n) = at {
            if n.key <= probe {
                best = Some(n.key);
                at = n.right.as_deref();
            } else {
                at = n.left.as_deref();
            }
        }
        best.filter(|k| k.agent == agent)
            .map_or(0, |k| k.seq.saturating_add(1))
    }

    /// The elements, sorted (what `content_run_set` returns for the same set).
    pub(crate) fn to_vec(&self) -> Vec<RawId> {
        self.iter().collect()
    }

    /// Whether the two hold the same elements: by length and hash, then (when those agree and the
    /// trees aren't one) element by element.
    pub(crate) fn same(&self, other: &PSet) -> bool {
        if self.len != other.len || self.hash != other.hash {
            return false;
        }
        same_root(&self.root, &other.root) || self.iter().eq(other.iter())
    }

    /// Its length and hash: equal for equal sets built with one [`PHasher`].
    pub(crate) fn sig(&self) -> PSig {
        (self.len, self.hash)
    }
}

fn same_root(a: &Link, b: &Link) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => Rc::ptr_eq(x, y),
        (None, None) => true,
        _ => false,
    }
}

/// The treap insert of a key not in the tree, copying a node only where it is shared.
fn insert_at(link: &mut Link, key: RawId, prio: u64) {
    let Some(rc) = link else {
        *link = Some(Rc::new(Node {
            key,
            prio,
            left: None,
            right: None,
        }));
        return;
    };
    let n = Rc::make_mut(rc);
    if key < n.key {
        insert_at(&mut n.left, key, prio);
        if n.left.as_ref().is_some_and(|l| l.prio > n.prio) {
            rotate_right(link);
        }
    } else {
        insert_at(&mut n.right, key, prio);
        if n.right.as_ref().is_some_and(|r| r.prio > n.prio) {
            rotate_left(link);
        }
    }
}

fn rotate_right(link: &mut Link) {
    let Some(mut n) = link.take() else { return };
    let Some(mut l) = Rc::make_mut(&mut n).left.take() else {
        *link = Some(n);
        return;
    };
    Rc::make_mut(&mut n).left = Rc::make_mut(&mut l).right.take();
    Rc::make_mut(&mut l).right = Some(n);
    *link = Some(l);
}

fn rotate_left(link: &mut Link) {
    let Some(mut n) = link.take() else { return };
    let Some(mut r) = Rc::make_mut(&mut n).right.take() else {
        *link = Some(n);
        return;
    };
    Rc::make_mut(&mut n).right = Rc::make_mut(&mut r).left.take();
    Rc::make_mut(&mut r).left = Some(n);
    *link = Some(r);
}

/// In-order iteration.
pub(crate) struct Iter<'a> {
    stack: Vec<&'a Node>,
}

impl<'a> Iter<'a> {
    fn descend(&mut self, mut at: Option<&'a Node>) {
        while let Some(n) = at {
            self.stack.push(n);
            at = n.left.as_deref();
        }
    }
}

impl Iterator for Iter<'_> {
    type Item = RawId;

    fn next(&mut self) -> Option<RawId> {
        let n = self.stack.pop()?;
        self.descend(n.right.as_deref());
        Some(n.key)
    }
}

/// The fuzz rig's check (`cfg(fuzzing)`, never in a normal build): `data` read as operations on
/// four sets beside four `BTreeSet`s, three bytes an
/// operation (op, then two bytes of an id); after each, every set must hold what its model holds.
/// Panics on a difference.
#[cfg(fuzzing)]
pub fn fuzz_ops(data: &[u8]) {
    use std::collections::BTreeSet;
    let mut n = [0u8; 16];
    for (d, b) in n.iter_mut().zip(data) {
        *d = *b;
    }
    let h = PHasher::new(&PSetKey::from_nonce(n));
    let mut ps: Vec<PSet> = vec![PSet::default(); 4];
    let mut bs: Vec<BTreeSet<RawId>> = vec![BTreeSet::new(); 4];
    let (ops, _) = data.as_chunks::<3>();
    for &[op, x, y] in ops.iter().take(4096) {
        let (a, b) = (usize::from(op >> 2) % 4, usize::from(op >> 4) % 4);
        let k = RawId::new(u64::from(x % 8), u64::from(y));
        let (Some(pb), Some(bb)) = (ps.get(b).cloned(), bs.get(b).cloned()) else {
            continue;
        };
        let (Some(pa), Some(ba)) = (ps.get_mut(a), bs.get_mut(a)) else {
            continue;
        };
        match op & 3 {
            0 => assert_eq!(pa.insert(&h, k), ba.insert(k), "FZ-PSET insert"),
            1 => (*pa, *ba) = (pb, bb),
            2 => {
                pa.union_with(&h, &pb);
                ba.extend(bb);
            }
            _ => assert_eq!(pa.same(&pb), *ba == bb, "FZ-PSET same"),
        }
        for (p, m) in ps.iter().zip(&bs) {
            assert_eq!(p.len(), m.len() as u64, "FZ-PSET len");
            assert!(p.iter().eq(m.iter().copied()), "FZ-PSET elements");
            assert_eq!(p.contains(k), m.contains(&k), "FZ-PSET contains");
        }
    }
}
