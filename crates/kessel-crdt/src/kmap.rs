//! A key is stored as an [`SKey`]: its bytes inline up to [`INLINE`] bytes (every list key, the
//! common grid cell `r123456\x1fc12`; no allocation, so a path copy clones no heap), else an
//! `Arc<[u8]>` (a clone is a refcount). **Order and equality are by bytes**, whatever the
//! representation, so the map's order is the keys' byte order (the old map's, a `String`'s).

use std::marker::PhantomData;
use std::sync::Arc;

use crate::cmap::ChunkMap;
use crate::structured::Key;

/// The longest key held inline.
pub(crate) const INLINE: usize = 30;

/// A stored key (module docs).
#[derive(Clone)]
pub(crate) enum SKey {
    Inline { len: u8, b: [u8; INLINE] },
    Shared(Arc<[u8]>),
}

impl SKey {
    pub(crate) fn new(s: &[u8]) -> SKey {
        if s.len() <= INLINE {
            let mut b = [0u8; INLINE];
            if let Some(d) = b.get_mut(..s.len()) {
                d.copy_from_slice(s);
            }
            SKey::Inline {
                len: s.len() as u8,
                b,
            }
        } else {
            SKey::Shared(Arc::from(s))
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            SKey::Inline { len, b } => b.get(..usize::from(*len)).unwrap_or(&[]),
            SKey::Shared(a) => a,
        }
    }
}

impl PartialEq for SKey {
    fn eq(&self, o: &Self) -> bool {
        self.bytes() == o.bytes()
    }
}
impl Eq for SKey {}
impl PartialOrd for SKey {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for SKey {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.bytes().cmp(o.bytes())
    }
}
impl std::fmt::Debug for SKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", String::from_utf8_lossy(self.bytes()))
    }
}

/// A key a [`KMap`] is typed by (stored as an [`SKey`], given back as itself).
pub(crate) trait KeyOf: Clone {
    fn from_bytes(b: &[u8]) -> Self;
}
impl KeyOf for Key {
    fn from_bytes(b: &[u8]) -> Self {
        Key::checked(String::from_utf8_lossy(b).into_owned())
    }
}
impl KeyOf for String {
    fn from_bytes(b: &[u8]) -> Self {
        String::from_utf8_lossy(b).into_owned()
    }
}

/// A key to look up by: a list key or a string.
pub(crate) trait KeyArg {
    fn key_bytes(&self) -> &[u8];
}
impl KeyArg for Key {
    fn key_bytes(&self) -> &[u8] {
        self.as_str().as_bytes()
    }
}
impl KeyArg for str {
    fn key_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}
impl KeyArg for String {
    fn key_bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

/// A sorted map from keys `K` (stored as [`SKey`]s) to `V`, persistent (module docs).
pub(crate) struct KMap<K, V> {
    m: ChunkMap<SKey, V>,
    _k: PhantomData<fn() -> K>,
}

impl<K, V> Clone for KMap<K, V> {
    fn clone(&self) -> Self {
        KMap {
            m: self.m.clone(),
            _k: PhantomData,
        }
    }
}

impl<K, V> Default for KMap<K, V> {
    fn default() -> Self {
        KMap {
            m: ChunkMap::default(),
            _k: PhantomData,
        }
    }
}

impl<K, V: std::fmt::Debug> std::fmt::Debug for KMap<K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.m.fmt(f)
    }
}

impl<K: KeyOf, V: Clone> KMap<K, V> {
    /// The tree's node bytes, O(1) (the meter).
    pub(crate) fn heap_bytes(&self) -> usize {
        self.m.heap_bytes()
    }

    pub(crate) fn len(&self) -> usize {
        self.m.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.m.len() == 0
    }

    pub(crate) fn get<Q: KeyArg + ?Sized>(&self, k: &Q) -> Option<&V> {
        self.m.get(&SKey::new(k.key_bytes()))
    }

    pub(crate) fn contains_key<Q: KeyArg + ?Sized>(&self, k: &Q) -> bool {
        self.get(k).is_some()
    }

    /// Insert or replace.
    pub(crate) fn insert<Q: KeyArg + ?Sized>(&mut self, k: &Q, v: V) {
        self.m.insert(SKey::new(k.key_bytes()), v);
    }

    /// The value at `k`, inserted with `f` if absent.
    pub(crate) fn entry_or_insert_with<Q: KeyArg + ?Sized>(
        &mut self,
        k: &Q,
        f: impl FnOnce() -> V,
    ) -> &mut V {
        let sk = SKey::new(k.key_bytes());
        if !self.m.contains_key(&sk) {
            self.m.insert(sk.clone(), f());
        }
        match self.m.get_mut(&sk) {
            Some(v) => v,
            None => unreachable!("inserted just above"),
        }
    }

    /// Every entry in key (byte) order, the key given back as a `K`.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (K, &V)> + '_ {
        self.m.iter().map(|(k, v)| (K::from_bytes(k.bytes()), v))
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &V> + '_ {
        self.m.iter().map(|(_, v)| v)
    }
}
