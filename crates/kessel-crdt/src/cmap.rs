//! Persistent sorted maps and vectors: trees of `Arc`'d nodes, copy-on-write per path.
//!
//! **Cost model.** Cloning one costs O(1) (one `Arc`). The first write after a
//! clone copies the nodes on the path it walks, root to leaf: O(depth × node size), with
//! depth O(log n) (fan-out [`CHUNK`]); later writes to the now-unshared path are in place.
//! With no clone alive, nothing is copied (`Arc::make_mut` sees a unique owner).
//!
//! - [`SumMap`] (and [`ChunkMap`], the same without a summary): a B+tree. Leaves hold at most
//!   [`CHUNK`] entries in key order, inner nodes at most [`CHUNK`] children, each with its
//!   subtree's first key and summary; no node is empty. Lookups are one binary search per
//!   level. A summary (`Measure`) adds order statistics: the rope's leaf sequence finds a byte
//!   offset and the bytes before a leaf in O(depth × node size).
//! - [`ChunkVec`]: an append-only vector as a radix tree of fan-out [`VCHUNK`] (every leaf
//!   full but the last). Index lookups walk one node per level.
//!
//! No hashing anywhere. A node copied by a write keeps its capacity, so a
//! structure's size never depends on whether a clone was alive.
//!
//! **Heap counters.** `heap_bytes()` is O(1) and exact by structure size: every node's `Arc`
//! allocation (two counts and the node) and its vector's capacity, as allocated; the values'
//! own heap is not included. Each write adjusts the counter by the allocations it changed.

use std::mem::size_of;
use std::sync::Arc;

/// `Arc::make_mut` on a tree node: a node a clone shares is copied first (test builds count each
/// copy: [`cow_count`]; each copy also calls [`copy_note`]).
#[inline]
fn cow<T: Clone>(a: &mut Arc<T>) -> &mut T {
    copy_note(a);
    Arc::make_mut(a)
}

/// A write about to copy a shared node (copy on write).
fn copy_note<T>(node: &Arc<T>) {
    let _ = node;
}

/// Most entries per leaf and children per inner node.
pub(crate) const CHUNK: usize = 64;

/// An `Arc`'s own allocation beyond its value: the strong and weak counts.
const ARC_HDR: usize = 16;

/// Room for one more item in a node's vector, never past `CHUNK + 1` slots (a node splits
/// past [`CHUNK`]): the first growth goes straight to the cap, as the chunked map always did.
fn reserve_one<T>(v: &mut Vec<T>) {
    if v.len() == v.capacity() {
        v.reserve_exact((CHUNK + 1).saturating_sub(v.len()).max(1));
    }
}

/// A vector with the same capacity as `v` and clones of its items (a node copied by a write
/// keeps its size: no shrink to fit, so the heap counters stay exact).
fn clone_with_capacity<T: Clone>(v: &[T], capacity: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(capacity.max(v.len()));
    out.extend(v.iter().cloned());
    out
}

// ---------------------------------------------------------------------------------------
// the map

/// What a [`SumMap`] keeps per subtree about its values (an order statistic). `()` keeps
/// nothing (a plain sorted map, [`ChunkMap`]).
pub(crate) trait Measure<V>: Copy + Default + std::fmt::Debug + PartialEq {
    /// One value's measure.
    fn of(v: &V) -> Self;
    /// Two measures combined (associative, `Default` the identity).
    fn plus(self, other: Self) -> Self;
    /// `self` without `other`, a part of it: `a.plus(b).minus(b) == a`. An update replaces one
    /// value's measure in each summary on its path with it, instead of combining every sibling
    /// again (a leaf of the rope's sequence holds up to [`CHUNK`] leaves, each behind an `Arc`).
    fn minus(self, other: Self) -> Self;
}

impl<V> Measure<V> for () {
    fn of(_: &V) -> Self {}
    fn plus(self, _: Self) -> Self {}
    fn minus(self, _: Self) -> Self {}
}

#[derive(Debug)]
enum Node<K, V, S> {
    Leaf(Vec<(K, V)>),
    Inner(Vec<Child<K, V, S>>),
}

/// An inner node's child: its subtree's first key (exact: the least key under it), its
/// summary and the node.
#[derive(Debug)]
struct Child<K, V, S> {
    first: K,
    sum: S,
    node: Arc<Node<K, V, S>>,
}

impl<K: Clone, V, S: Copy> Clone for Child<K, V, S> {
    fn clone(&self) -> Self {
        Child {
            first: self.first.clone(),
            sum: self.sum,
            node: Arc::clone(&self.node),
        }
    }
}

impl<K: Clone, V: Clone, S: Copy> Clone for Node<K, V, S> {
    fn clone(&self) -> Self {
        match self {
            Node::Leaf(es) => Node::Leaf(clone_with_capacity(es, es.capacity())),
            Node::Inner(cs) => Node::Inner(clone_with_capacity(cs, cs.capacity())),
        }
    }
}

impl<K: Ord + Clone, V: Clone, S: Measure<V>> Node<K, V, S> {
    /// The node's own allocations: its `Arc` and its vector's capacity.
    fn bytes(&self) -> usize {
        ARC_HDR
            + size_of::<Self>()
            + match self {
                Node::Leaf(es) => es.capacity() * size_of::<(K, V)>(),
                Node::Inner(cs) => cs.capacity() * size_of::<Child<K, V, S>>(),
            }
    }

    fn is_empty(&self) -> bool {
        match self {
            Node::Leaf(es) => es.is_empty(),
            Node::Inner(cs) => cs.is_empty(),
        }
    }

    fn first(&self) -> Option<K> {
        match self {
            Node::Leaf(es) => es.first().map(|e| e.0.clone()),
            Node::Inner(cs) => cs.first().map(|c| c.first.clone()),
        }
    }

    fn sum(&self) -> S {
        match self {
            Node::Leaf(es) => es.iter().fold(S::default(), |a, e| a.plus(S::of(&e.1))),
            Node::Inner(cs) => cs.iter().fold(S::default(), |a, c| a.plus(c.sum)),
        }
    }
}

impl<K: Ord + Clone, V: Clone, S: Measure<V>> Child<K, V, S> {
    fn of(node: Arc<Node<K, V, S>>) -> Option<Self> {
        let first = node.first()?;
        Some(Child {
            first,
            sum: node.sum(),
            node,
        })
    }

    /// Re-read the first key and the summary after a write below.
    fn refresh(&mut self) {
        if let Some(f) = self.node.first() {
            self.first = f;
        }
        self.sum = self.node.sum();
    }
}

/// The child of `cs` whose subtree holds `k`'s place: the last whose first key is ≤ `k`, or 0.
fn route<K: Ord, V, S>(cs: &[Child<K, V, S>], k: &K) -> usize {
    cs.partition_point(|c| c.first <= *k).saturating_sub(1)
}

/// The first entry with a key > `k` (`strict`) or ≥ `k` under `node`: its leaf and index.
fn seek_from<'a, K: Ord, V, S>(
    node: &'a Node<K, V, S>,
    k: &K,
    strict: bool,
) -> Option<(&'a [(K, V)], usize)> {
    match node {
        Node::Leaf(es) => {
            let j = if strict {
                es.partition_point(|e| e.0 <= *k)
            } else {
                es.partition_point(|e| e.0 < *k)
            };
            (j < es.len()).then_some((es.as_slice(), j))
        }
        Node::Inner(cs) => {
            let ci = route(cs, k);
            if let Some(found) = cs.get(ci).and_then(|c| seek_from(&c.node, k, strict)) {
                return Some(found);
            }
            // every key under child ci is before k: the next child's first entry (its first key
            // is > k, as ci is the last child starting at or before k)
            cs.get(ci + 1).map(|c| leftmost(&c.node))
        }
    }
}

/// The first leaf under `n`.
fn leftmost<K, V, S>(mut n: &Node<K, V, S>) -> (&[(K, V)], usize) {
    loop {
        match n {
            Node::Leaf(es) => return (es.as_slice(), 0),
            Node::Inner(cs) => match cs.first() {
                Some(c) => n = &*c.node,
                None => return (&[], 0),
            },
        }
    }
}

/// What [`ins`] returns: the old value and, if the node split, its new right sibling.
type InsOut<K, V, S> = (Option<V>, Option<Child<K, V, S>>);

/// [`SumMap::walk_weighted`] under `node`: the values whose measure it read.
fn walk_weighted_in<K, V, S: Measure<V>>(
    node: &Node<K, V, S>,
    w: &impl Fn(&S) -> u64,
    f: &mut impl FnMut(&V),
) -> u64 {
    match node {
        Node::Leaf(es) => {
            for e in es {
                if w(&S::of(&e.1)) > 0 {
                    f(&e.1);
                }
            }
            es.len() as u64
        }
        Node::Inner(cs) => {
            let mut read = 0;
            for c in cs {
                // (test-only check removed)
                if w(&c.sum) > 0 {
                    read += walk_weighted_in(&c.node, w, f);
                }
            }
            read
        }
    }
}

/// Insert under `node`; returns the old value and, if the node split, its new right sibling.
///
/// `edge`: `node` is on the map's rightmost path. A full node there that grows at its end (the
/// key past every key in the map: keys arriving in rising order) splits off only its last item
/// and stays full: in-order inserts then leave every node but
/// those on the rightmost path full, not half full. Any other split is at the middle, as before.
fn ins<K: Ord + Clone, V: Clone, S: Measure<V>>(
    node: &mut Arc<Node<K, V, S>>,
    k: K,
    v: V,
    heap: &mut usize,
    edge: bool,
) -> InsOut<K, V, S> {
    let n = cow(node);
    let before = n.bytes();
    let (old, split) = match &mut *n {
        Node::Leaf(es) => match es.binary_search_by(|e| e.0.cmp(&k)) {
            Ok(j) => (es.get_mut(j).map(|e| std::mem::replace(&mut e.1, v)), None),
            Err(j) => {
                let at_end = edge && j == es.len();
                reserve_one(es);
                es.insert(j, (k, v));
                let split = if es.len() > CHUNK {
                    let at = if at_end { es.len() - 1 } else { es.len() / 2 };
                    Some(Node::Leaf(es.split_off(at)))
                } else {
                    None
                };
                (None, split)
            }
        },
        Node::Inner(cs) => {
            let ci = route(cs, &k);
            let last = ci + 1 == cs.len();
            let (old, below) = match cs.get_mut(ci) {
                Some(c) => {
                    let r = ins(&mut c.node, k, v, heap, edge && last);
                    c.refresh();
                    r
                }
                None => (None, None),
            };
            let mut split = None;
            if let Some(s) = below {
                reserve_one(cs);
                cs.insert(ci + 1, s);
                if cs.len() > CHUNK {
                    let at = if edge && last {
                        cs.len() - 1
                    } else {
                        cs.len() / 2
                    };
                    split = Some(Node::Inner(cs.split_off(at)));
                }
            }
            (old, split)
        }
    };
    *heap = (*heap + n.bytes()).saturating_sub(before);
    let split = split.and_then(|s| {
        *heap += s.bytes();
        Child::of(Arc::new(s))
    });
    (old, split)
}

/// Remove `k` under `node` (it is held there); an emptied child goes.
fn rem<K: Ord + Clone, V: Clone, S: Measure<V>>(
    node: &mut Arc<Node<K, V, S>>,
    k: &K,
    heap: &mut usize,
) -> Option<V> {
    match cow(node) {
        Node::Leaf(es) => {
            let j = es.binary_search_by(|e| e.0.cmp(k)).ok()?;
            Some(es.remove(j).1)
        }
        Node::Inner(cs) => {
            let ci = route(cs, k);
            let c = cs.get_mut(ci)?;
            let v = rem(&mut c.node, k, heap)?;
            if c.node.is_empty() {
                let gone = cs.remove(ci);
                *heap = heap.saturating_sub(gone.node.bytes());
            } else {
                c.refresh();
            }
            Some(v)
        }
    }
}

/// Apply `f` to the value at `k` under `node` (it is held there), updating the summaries on
/// the path: each loses the value's measure before and gains its measure after
/// ([`Measure::minus`]; the keys don't move). Returns `f`'s result and the two measures.
fn upd<K: Ord + Clone, V: Clone, S: Measure<V>, T>(
    node: &mut Arc<Node<K, V, S>>,
    k: &K,
    f: impl FnOnce(&mut V) -> T,
) -> Option<(T, S, S)> {
    match cow(node) {
        Node::Leaf(es) => {
            let j = es.binary_search_by(|e| e.0.cmp(k)).ok()?;
            let e = es.get_mut(j)?;
            let before = S::of(&e.1);
            let out = f(&mut e.1);
            Some((out, before, S::of(&e.1)))
        }
        Node::Inner(cs) => {
            let ci = route(cs, k);
            let c = cs.get_mut(ci)?;
            let (out, before, after) = upd(&mut c.node, k, f)?;
            c.sum = c.sum.minus(before).plus(after);
            Some((out, before, after))
        }
    }
}

/// Entries per leaf and children per inner node a bottom-up build leaves: three quarters full.
const FILL: usize = if CHUNK * 3 / 4 > 2 { CHUNK * 3 / 4 } else { 2 };

/// A [`SumMap`] built bottom up from entries pushed strictly ascending by key (for
/// the streaming load): exactly the tree [`SumMap::from_sorted`] built from a list (the same
/// nodes, fills and capacities), with no list of the entries or of a level's nodes. One open node
/// per level: O(log n) besides the tree itself.
#[derive(Debug)]
pub(crate) struct SortedBuilder<K, V, S> {
    /// The leaf being filled.
    leaf: Vec<(K, V)>,
    /// Per level above the leaves, the children of its node being filled.
    levels: Vec<Vec<Child<K, V, S>>>,
    len: usize,
    heap: usize,
}

impl<K: Ord + Clone, V: Clone, S: Measure<V>> Default for SortedBuilder<K, V, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord + Clone, V: Clone, S: Measure<V>> SortedBuilder<K, V, S> {
    /// An empty build.
    pub(crate) fn new() -> Self {
        SortedBuilder {
            leaf: Vec::new(),
            levels: Vec::new(),
            len: 0,
            heap: 0,
        }
    }

    /// The next entry, its key above every key pushed before.
    pub(crate) fn push(&mut self, k: K, v: V) {
        debug_assert!(
            self.leaf.last().is_none_or(|l| l.0 < k),
            "a sorted build's keys ascend"
        );
        if self.leaf.capacity() == 0 {
            self.leaf = Vec::with_capacity(CHUNK + 1);
        }
        self.leaf.push((k, v));
        self.len += 1;
        if self.leaf.len() == FILL {
            let leaf = std::mem::take(&mut self.leaf);
            self.close(0, Node::Leaf(leaf));
        }
    }

    /// Node `n` closed, its child put in the node being filled at `level` (0: the level above the
    /// leaves), which closes in turn when it fills.
    fn close(&mut self, level: usize, n: Node<K, V, S>) {
        self.heap += n.bytes();
        let Some(c) = Child::of(Arc::new(n)) else {
            return;
        };
        while self.levels.len() <= level {
            self.levels.push(Vec::new());
        }
        let Some(up) = self.levels.get_mut(level) else {
            return;
        };
        if up.capacity() == 0 {
            *up = Vec::with_capacity(CHUNK + 1);
        }
        up.push(c);
        if up.len() == FILL {
            let cs = std::mem::take(up);
            self.close(level + 1, Node::Inner(cs));
        }
    }

    /// The map: every node still being filled closed, bottom up, as [`SumMap::from_sorted`]
    /// closes a level's last, short group; the root is the one child left at the top.
    pub(crate) fn finish(mut self) -> SumMap<K, V, S> {
        let mut out = SumMap::new();
        out.len = self.len;
        if !self.leaf.is_empty() {
            let leaf = std::mem::take(&mut self.leaf);
            self.close(0, Node::Leaf(leaf));
        }
        let mut level = 0usize;
        loop {
            let above = self.levels.iter().skip(level + 1).any(|l| !l.is_empty());
            let Some(cs) = self.levels.get_mut(level) else {
                break;
            };
            if !above && cs.len() <= 1 {
                out.root = cs.pop().map(|c| c.node);
                break;
            }
            if !cs.is_empty() {
                let cs = std::mem::take(cs);
                self.close(level + 1, Node::Inner(cs));
            }
            level += 1;
        }
        out.heap = self.heap;
        out.resum();
        out
    }
}

/// A sorted map from `K` to `V` in a persistent B+tree, with a summary `S` of its values per
/// subtree (module docs).
#[derive(Debug)]
pub(crate) struct SumMap<K, V, S = ()> {
    root: Option<Arc<Node<K, V, S>>>,
    len: usize,
    /// Heap bytes of the nodes (O(1) to read; module docs).
    heap: usize,
    /// The summary of every value.
    sum: S,
}

/// A sorted map in a persistent B+tree (no summary).
pub(crate) type ChunkMap<K, V> = SumMap<K, V, ()>;

impl<K: Clone, V, S: Copy> Clone for SumMap<K, V, S> {
    fn clone(&self) -> Self {
        SumMap {
            root: self.root.clone(),
            len: self.len,
            heap: self.heap,
            sum: self.sum,
        }
    }
}

impl<K, V, S: Default> Default for SumMap<K, V, S> {
    fn default() -> Self {
        SumMap {
            root: None,
            len: 0,
            heap: 0,
            sum: S::default(),
        }
    }
}

impl<K: Ord + Clone, V: Clone, S: Measure<V>> SumMap<K, V, S> {
    /// An empty map.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Entries held.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// A map of `items`, strictly ascending by key, built bottom up: O(n), a leaf three quarters
    /// full (the fill its splits keep), where `n` inserts are O(n log n) and half full. Through
    /// [`SortedBuilder`], which keeps no list of a level's nodes.
    pub(crate) fn from_sorted(items: Vec<(K, V)>) -> Self {
        let mut b = SortedBuilder::new();
        for (k, v) in items {
            b.push(k, v);
        }
        b.finish()
    }

    /// The summary of every value, O(1).
    pub(crate) fn sum(&self) -> S {
        self.sum
    }

    /// Bytes held by the nodes (structure size, for the meter), O(1). Values' own heap is not
    /// included.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.heap
    }

    /// The leaf where `k` is or would go.
    fn leaf_of(&self, k: &K) -> Option<&[(K, V)]> {
        let mut n: &Node<K, V, S> = self.root.as_deref()?;
        loop {
            match n {
                Node::Leaf(es) => return Some(es.as_slice()),
                Node::Inner(cs) => n = &*cs.get(route(cs, k))?.node,
            }
        }
    }

    /// The value at `k`.
    pub(crate) fn get(&self, k: &K) -> Option<&V> {
        let es = self.leaf_of(k)?;
        let j = es.binary_search_by(|e| e.0.cmp(k)).ok()?;
        es.get(j).map(|e| &e.1)
    }

    /// The entry with the greatest key ≤ `k`. (Every first key on the path is exact, so the
    /// leaf `k` routes to starts at or before `k` unless `k` is before every key.)
    pub(crate) fn floor(&self, k: &K) -> Option<(K, &V)> {
        let es = self.leaf_of(k)?;
        let j = es.partition_point(|e| e.0 <= *k);
        es.get(j.checked_sub(1)?).map(|e| (e.0.clone(), &e.1))
    }

    /// Whether `k` is held.
    pub(crate) fn contains_key(&self, k: &K) -> bool {
        self.get(k).is_some()
    }

    fn resum(&mut self) {
        self.sum = self.root.as_ref().map_or_else(S::default, |r| r.sum());
    }

    /// Insert or replace; returns the old value. Copies the path to `k`'s leaf if shared.
    pub(crate) fn insert(&mut self, k: K, v: V) -> Option<V> {
        // (test-only check removed)
        if self.root.is_none() {
            let n = Node::Leaf(vec![(k, v)]);
            self.heap += n.bytes();
            self.root = Some(Arc::new(n));
            self.len = 1;
            self.resum();
            return None;
        }
        let (old, split) = match self.root.as_mut() {
            Some(root) => ins(root, k, v, &mut self.heap, true),
            None => (None, None),
        };
        if let Some(sib) = split {
            // the root split: a new root above the two halves
            if let Some(left) = self.root.take().and_then(Child::of) {
                let n = Node::Inner(vec![left, sib]);
                self.heap += n.bytes();
                self.root = Some(Arc::new(n));
            }
        }
        if old.is_none() {
            self.len += 1;
        }
        self.resum();
        old
    }

    /// Remove `k`; returns its value. Copies the path to `k`'s leaf if shared.
    pub(crate) fn remove(&mut self, k: &K) -> Option<V> {
        if !self.contains_key(k) {
            return None;
        }
        let v = rem(self.root.as_mut()?, k, &mut self.heap)?;
        self.len -= 1;
        // an empty root goes; an inner root with one child gives way to it
        while let Some(r) = self.root.as_ref() {
            if r.is_empty() {
                let b = r.bytes();
                self.heap = self.heap.saturating_sub(b);
                self.root = None;
                break;
            }
            let only = match &**r {
                Node::Inner(cs) if cs.len() == 1 => cs.first().map(|c| Arc::clone(&c.node)),
                _ => None,
            };
            let Some(only) = only else { break };
            let b = r.bytes();
            self.heap = self.heap.saturating_sub(b);
            self.root = Some(only);
        }
        self.resum();
        Some(v)
    }

    /// Apply `f` to the value at `k` (copying its path if shared) and refresh the summaries;
    /// `None` if `k` isn't held.
    pub(crate) fn update<T>(&mut self, k: &K, f: impl FnOnce(&mut V) -> T) -> Option<T> {
        if !self.contains_key(k) {
            return None;
        }
        let (out, before, after) = upd(self.root.as_mut()?, k, f)?;
        self.sum = self.sum.minus(before).plus(after);
        Some(out)
    }

    /// The entries with keys ≥ `k`, in order.
    pub(crate) fn range_from(&self, k: &K) -> Iter<'_, K, V, S> {
        let root = self.root.as_deref();
        let (leaf, j) = root
            .and_then(|r| seek_from(r, k, false))
            .unwrap_or((&[], 0));
        Iter { root, leaf, j }
    }

    /// Every entry, in order.
    pub(crate) fn iter(&self) -> Iter<'_, K, V, S> {
        let root = self.root.as_deref();
        let (leaf, j) = root.map_or((&[][..], 0), leftmost);
        Iter { root, leaf, j }
    }

    /// The keys, in order.
    #[allow(dead_code)]
    pub(crate) fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.iter().map(|(k, _)| k.clone())
    }

    /// The first entry at which the running total of `w` (over the values' measures, in key
    /// order) passes `target`, with the total before it; `None` if the whole total is ≤
    /// `target`. One walk down: O(depth × node size).
    pub(crate) fn seek(&self, target: u64, w: impl Fn(&S) -> u64) -> Option<(K, &V, u64)> {
        let mut n: &Node<K, V, S> = self.root.as_deref()?;
        let mut acc = 0u64;
        loop {
            match n {
                Node::Leaf(es) => {
                    for e in es {
                        let x = w(&S::of(&e.1));
                        if acc.saturating_add(x) > target {
                            return Some((e.0.clone(), &e.1, acc));
                        }
                        acc = acc.saturating_add(x);
                    }
                    return None;
                }
                Node::Inner(cs) => {
                    let mut next = None;
                    for c in cs {
                        let x = w(&c.sum);
                        if acc.saturating_add(x) > target {
                            next = Some(&*c.node);
                            break;
                        }
                        acc = acc.saturating_add(x);
                    }
                    n = next?;
                }
            }
        }
    }

    /// Every value whose `w` is not 0, in key order, given to `f`; a subtree whose `w` is 0 is
    /// skipped without entering it. Returns the values whose measure it read. It enters a leaf
    /// node only when the node holds a value `f` is given, so it reads at most [`CHUNK`] values
    /// per call of `f`: on a sequence that is mostly zero-weight, O(depth x CHUNK) per call, not
    /// O(len). It trusts the subtree summaries: a stale one hides its subtree.
    pub(crate) fn walk_weighted(&self, w: impl Fn(&S) -> u64, mut f: impl FnMut(&V)) -> u64 {
        match self.root.as_deref() {
            Some(r) => walk_weighted_in(r, &w, &mut f),
            None => 0,
        }
    }

    /// The value at `k` and the summary of the values with keys < `k` ([`SumMap::get`] and
    /// [`SumMap::prefix`] in one walk down).
    pub(crate) fn get_with_prefix(&self, k: &K) -> Option<(&V, S)> {
        let mut acc = S::default();
        let mut n = self.root.as_deref()?;
        loop {
            match n {
                Node::Leaf(es) => {
                    for e in es {
                        if e.0 < *k {
                            acc = acc.plus(S::of(&e.1));
                        } else {
                            return (e.0 == *k).then_some((&e.1, acc));
                        }
                    }
                    return None;
                }
                Node::Inner(cs) => {
                    let ci = route(cs, k);
                    for c in cs.iter().take(ci) {
                        acc = acc.plus(c.sum);
                    }
                    n = &*cs.get(ci)?.node;
                }
            }
        }
    }

    /// The summary of the values with keys < `k`. One walk down.
    pub(crate) fn prefix(&self, k: &K) -> S {
        let mut acc = S::default();
        let Some(mut n) = self.root.as_deref() else {
            return acc;
        };
        loop {
            match n {
                Node::Leaf(es) => {
                    for e in es.iter().take_while(|e| e.0 < *k) {
                        acc = acc.plus(S::of(&e.1));
                    }
                    return acc;
                }
                Node::Inner(cs) => {
                    let ci = route(cs, k);
                    for c in cs.iter().take(ci) {
                        acc = acc.plus(c.sum);
                    }
                    match cs.get(ci) {
                        Some(c) => n = &*c.node,
                        None => return acc,
                    }
                }
            }
        }
    }
}

impl<K: Ord + Clone, V: Clone> SumMap<K, V, ()> {
    /// The value at `k`, writable (copies its path if shared). Only without a summary: a
    /// summarized map's values change through [`SumMap::update`].
    pub(crate) fn get_mut(&mut self, k: &K) -> Option<&mut V> {
        if !self.contains_key(k) {
            return None;
        }
        let mut node = self.root.as_mut()?;
        loop {
            match cow(node) {
                Node::Leaf(es) => {
                    let j = es.binary_search_by(|e| e.0.cmp(k)).ok()?;
                    return es.get_mut(j).map(|e| &mut e.1);
                }
                Node::Inner(cs) => {
                    let ci = route(cs, k);
                    node = &mut cs.get_mut(ci)?.node;
                }
            }
        }
    }

    /// The entry with the greatest key ≤ `k`, writable, in one walk down (copies its path if
    /// shared, even if there is none: for a caller that knows there is one).
    pub(crate) fn floor_mut(&mut self, k: &K) -> Option<(K, &mut V)> {
        let mut node = self.root.as_mut()?;
        loop {
            match cow(node) {
                Node::Leaf(es) => {
                    let j = es.partition_point(|e| e.0 <= *k).checked_sub(1)?;
                    return es.get_mut(j).map(|e| (e.0.clone(), &mut e.1));
                }
                Node::Inner(cs) => {
                    let ci = route(cs, k);
                    node = &mut cs.get_mut(ci)?.node;
                }
            }
        }
    }

    /// The value at `k`, inserted as `V::default()` first if absent (writable).
    pub(crate) fn entry_or_default(&mut self, k: K) -> &mut V
    where
        V: Default,
    {
        if !self.contains_key(&k) {
            self.insert(k.clone(), V::default());
        }
        match self.get_mut(&k) {
            Some(v) => v,
            None => unreachable_entry(),
        }
    }
}

impl<'a, K: Ord + Clone, V: Clone, S: Measure<V>> IntoIterator for &'a SumMap<K, V, S> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V, S>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<K: Ord + Clone, V: Clone, S: Measure<V>> std::ops::Index<&K> for SumMap<K, V, S> {
    type Output = V;
    #[allow(clippy::panic)]
    fn index(&self, k: &K) -> &V {
        match self.get(k) {
            Some(v) => v,
            None => panic!("ChunkMap: no such key"),
        }
    }
}

/// `entry_or_default` just inserted the key; a miss is a bug in this module.
#[allow(clippy::panic)]
fn unreachable_entry() -> ! {
    panic!("ChunkMap::entry_or_default: an inserted key is missing")
}

impl<K: Ord + Clone, V: Clone + PartialEq, S: Measure<V>> PartialEq for SumMap<K, V, S> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && self
                .iter()
                .zip(other.iter())
                .all(|((a, x), (b, y))| a == b && x == y)
    }
}

impl<K: Ord + Clone, V: Clone + Eq, S: Measure<V>> Eq for SumMap<K, V, S> {}

/// An in-order iterator over a [`SumMap`]. When a leaf runs out it walks down again to the
/// first key past the leaf's last (O(depth) per leaf, nothing allocated).
pub(crate) struct Iter<'a, K, V, S> {
    root: Option<&'a Node<K, V, S>>,
    leaf: &'a [(K, V)],
    j: usize,
}

impl<'a, K: Ord + Clone, V, S> Iterator for Iter<'a, K, V, S> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        if self.j >= self.leaf.len() {
            let last = self.leaf.last()?.0.clone();
            let (leaf, j) = self
                .root
                .and_then(|r| seek_from(r, &last, true))
                .unwrap_or((&[], 0));
            self.leaf = leaf;
            self.j = j;
        }
        let e = self.leaf.get(self.j)?;
        self.j += 1;
        Some((&e.0, &e.1))
    }
}

/// Heap bytes per entry of a [`ChunkMap`] of `slot`-byte entries, at the three-quarters fill
/// its splits keep: a leaf's `CHUNK + 1` slots, its `Arc` and node header, and its slot in
/// the parent (an estimate of 24 B with the parent's own share). What a metering estimate uses.
pub(crate) const fn map_slot_bytes(slot: usize) -> usize {
    map_slot_bytes_at(slot, CHUNK)
}

/// [`map_slot_bytes`] at fan-out `chunk` (a row prints the release value from a test build).
pub(crate) const fn map_slot_bytes_at(slot: usize, chunk: usize) -> usize {
    (slot * (chunk + 1) + ARC_HDR + 32 + 24) * 4 / (3 * chunk)
}

/// Heap bytes per key a `ChunkMap<K, V>` can hold, at most, built by inserts alone with fan-out
/// `chunk` (`CHUNK`; a parameter so a row can print the release value from a test build),
/// derived from its node layout, every level counted: a split leaves both halves at least
/// `chunk / 2` full and inserts only add, so every node but a root holds at least `h = chunk / 2`
/// items, each node allocated at `chunk + 1` slots (`reserve_one`) with its `Arc` and enum header.
/// Per key: a leaf's bytes over `h` keys, plus each inner level's over `h^l` keys, a geometric
/// sum at most an inner node's bytes over `h·(h − 1)`. Removes free nodes and never allocate, so
/// the bound holds per key ever inserted.
pub(crate) const fn map_bytes_per_key_half_full<K, V>(chunk: usize) -> usize {
    let h = chunk / 2;
    let node = ARC_HDR + size_of::<Node<K, V, ()>>();
    let leaf = node + (chunk + 1) * size_of::<(K, V)>();
    let inner = node + (chunk + 1) * size_of::<Child<K, V, ()>>();
    leaf.div_ceil(h) + inner.div_ceil(h * (h - 1))
}

// ---------------------------------------------------------------------------------------
// the vector

/// log₂ of the vector's fan-out.
const VBITS: u32 = 6;
/// The fan-out of a [`ChunkVec`] (items per leaf, children per inner node).
const VCHUNK: usize = 1 << VBITS;
const VMASK: usize = VCHUNK - 1;

#[derive(Debug)]
enum VNode<T> {
    Leaf(Vec<T>),
    Inner(Vec<Arc<VNode<T>>>),
}

impl<T: Clone> Clone for VNode<T> {
    fn clone(&self) -> Self {
        match self {
            VNode::Leaf(v) => VNode::Leaf(clone_with_capacity(v, v.capacity())),
            VNode::Inner(c) => VNode::Inner(clone_with_capacity(c, c.capacity())),
        }
    }
}

impl<T> VNode<T> {
    fn bytes(&self) -> usize {
        ARC_HDR
            + size_of::<Self>()
            + match self {
                VNode::Leaf(v) => v.capacity() * size_of::<T>(),
                VNode::Inner(c) => c.capacity() * size_of::<Arc<VNode<T>>>(),
            }
    }
}

/// Push onto a node's vector, doubling its capacity up to [`VCHUNK`] when full; returns the
/// bytes the vector grew by.
fn vpush<T>(v: &mut Vec<T>, x: T) -> usize {
    let cap = v.capacity();
    if v.len() == cap {
        let want = (cap * 2).clamp(1, VCHUNK);
        v.reserve_exact(want.saturating_sub(v.len()).max(1));
    }
    v.push(x);
    (v.capacity() - cap) * size_of::<T>()
}

/// A one-item leaf, wrapped in `levels` inner nodes; its bytes added to `heap`.
fn vpath<T>(x: T, levels: u32, heap: &mut usize) -> VNode<T> {
    let mut items = Vec::new();
    vpush(&mut items, x);
    let mut n = VNode::Leaf(items);
    *heap += n.bytes();
    for _ in 0..levels {
        let mut c = Vec::new();
        vpush(&mut c, Arc::new(n));
        n = VNode::Inner(c);
        *heap += n.bytes();
    }
    n
}

/// Append item `i` under `node` (at level `d`, leaves at 0).
fn vpush_at<T: Clone>(node: &mut Arc<VNode<T>>, d: u32, i: usize, x: T, heap: &mut usize) {
    match cow(node) {
        VNode::Leaf(items) => *heap += vpush(items, x),
        VNode::Inner(kids) => {
            let ci = (i >> (VBITS * d)) & VMASK;
            match kids.get_mut(ci) {
                Some(k) => vpush_at(k, d.saturating_sub(1), i, x, heap),
                None => {
                    let path = vpath(x, d.saturating_sub(1), heap);
                    *heap += vpush(kids, Arc::new(path));
                }
            }
        }
    }
}

fn vcollect_mut<'a, T: Clone>(n: &'a mut Arc<VNode<T>>, out: &mut Vec<&'a mut T>) {
    match cow(n) {
        VNode::Leaf(v) => out.extend(v.iter_mut()),
        VNode::Inner(c) => {
            for k in c.iter_mut() {
                vcollect_mut(k, out);
            }
        }
    }
}

/// An append-only vector in a persistent radix tree of fan-out [`VCHUNK`]: a clone is O(1);
/// the first write after a clone copies the path it touches (O(log n) nodes). What the event
/// graph's per-agent lines and apply order and the store's record index are kept in, so a
/// read snapshot is O(roots) to take and a fork O(1).
///
/// Two words: the root and the length. A push-only tree's
/// shape is a function of its length, so its height ([`ChunkVec::height`]) and heap bytes
/// ([`ChunkVec::heap_bytes`], [`vheap`]) are computed from it, not kept.
#[derive(Debug)]
pub(crate) struct ChunkVec<T> {
    root: Option<Arc<VNode<T>>>,
    len: usize,
}

/// The heap bytes of a [`ChunkVec`] of `len` items: every level's nodes, full but the last,
/// each vector at the capacity [`vpush`] grows it to (doubling, up to [`VCHUNK`]).
fn vheap<T>(len: usize) -> usize {
    let node = ARC_HDR + size_of::<VNode<T>>();
    let cap = |c: usize| c.next_power_of_two().min(VCHUNK);
    let (mut n, mut elem, mut total) = (len, size_of::<T>(), 0usize);
    while n > 0 {
        let nodes = n.div_ceil(VCHUNK);
        let last = n - VCHUNK * (nodes - 1);
        total += nodes * node + (nodes - 1) * VCHUNK * elem + cap(last) * elem;
        if nodes == 1 {
            break;
        }
        n = nodes;
        elem = size_of::<Arc<VNode<T>>>();
    }
    total
}

impl<T> Clone for ChunkVec<T> {
    fn clone(&self) -> Self {
        ChunkVec {
            root: self.root.clone(),
            len: self.len,
        }
    }
}

impl<T> Default for ChunkVec<T> {
    fn default() -> Self {
        ChunkVec { root: None, len: 0 }
    }
}

impl<T> ChunkVec<T> {
    /// Items held.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds nothing.
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Heap bytes (structure size), O(log n): a function of the length ([`vheap`]).
    pub(crate) fn heap_bytes(&self) -> usize {
        vheap::<T>(self.len)
    }

    /// The root's level (leaves at 0): the least `h` with `VCHUNK^(h + 1) >= len` (a push grows
    /// the tree a level exactly when it is full).
    fn height(&self) -> u32 {
        let (mut h, mut full) = (0, VCHUNK);
        while full < self.len {
            h += 1;
            full = full.saturating_mul(VCHUNK);
        }
        h
    }

    /// The leaf holding item `i`.
    fn leaf(&self, i: usize) -> Option<&[T]> {
        if i >= self.len {
            return None;
        }
        let mut n: &VNode<T> = self.root.as_deref()?;
        let mut d = self.height();
        loop {
            match n {
                VNode::Leaf(v) => return Some(v.as_slice()),
                VNode::Inner(c) => {
                    n = &**c.get((i >> (VBITS * d)) & VMASK)?;
                    d = d.checked_sub(1)?;
                }
            }
        }
    }

    /// Item `i`.
    pub(crate) fn get(&self, i: usize) -> Option<&T> {
        self.leaf(i)?.get(i & VMASK)
    }

    /// The last item.
    pub(crate) fn last(&self) -> Option<&T> {
        self.len.checked_sub(1).and_then(|i| self.get(i))
    }

    /// The items, in order.
    pub(crate) fn iter(&self) -> VIter<'_, T> {
        self.iter_from(0)
    }

    /// The items from index `i` on, in order (O(log n) to start).
    pub(crate) fn iter_from(&self, i: usize) -> VIter<'_, T> {
        VIter {
            v: self,
            front: i.min(self.len),
            back: self.len,
            f: (usize::MAX, &[]),
            b: (usize::MAX, &[]),
        }
    }

    /// The first index whose item fails `pred` (the items are partitioned by it).
    pub(crate) fn partition_point(&self, mut pred: impl FnMut(&T) -> bool) -> usize {
        let (mut lo, mut hi) = (0usize, self.len);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.get(mid) {
                Some(x) if pred(x) => lo = mid + 1,
                _ => hi = mid,
            }
        }
        lo
    }

    /// Binary search by a key the items are sorted by.
    pub(crate) fn binary_search_by_key<B: Ord>(
        &self,
        b: &B,
        mut f: impl FnMut(&T) -> B,
    ) -> Result<usize, usize> {
        let i = self.partition_point(|x| f(x) < *b);
        match self.get(i) {
            Some(x) if f(x) == *b => Ok(i),
            _ => Err(i),
        }
    }
}

impl<T: Clone> ChunkVec<T> {
    /// Append (copies the path to the last leaf if shared).
    pub(crate) fn push(&mut self, x: T) {
        let i = self.len;
        // the shape is a function of the length (`vheap`): the growth vpush reports isn't kept
        let mut grew = 0usize;
        match self.root.take() {
            None => {
                self.root = Some(Arc::new(vpath(x, 0, &mut grew)));
            }
            Some(mut root) => {
                let mut height = self.height();
                // full at this height: a new root above it
                if VCHUNK.checked_pow(height + 1) == Some(i) {
                    let mut c = Vec::new();
                    vpush(&mut c, root);
                    root = Arc::new(VNode::Inner(c));
                    height += 1;
                }
                vpush_at(&mut root, height, i, x, &mut grew);
                self.root = Some(root);
            }
        }
        self.len += 1;
    }

    /// Item `i`, writable (copies its path if shared).
    pub(crate) fn get_mut(&mut self, i: usize) -> Option<&mut T> {
        if i >= self.len {
            return None;
        }
        let mut d = self.height();
        let mut node = self.root.as_mut()?;
        loop {
            match cow(node) {
                VNode::Leaf(v) => return v.get_mut(i & VMASK),
                VNode::Inner(c) => {
                    node = c.get_mut((i >> (VBITS * d)) & VMASK)?;
                    d = d.checked_sub(1)?;
                }
            }
        }
    }

    /// The items, writable (copies every shared node).
    #[allow(dead_code)]
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> + '_ {
        let mut out = Vec::with_capacity(self.len);
        if let Some(r) = self.root.as_mut() {
            vcollect_mut(r, &mut out);
        }
        out.into_iter()
    }
}

impl<T: Clone> std::ops::Index<usize> for ChunkVec<T> {
    type Output = T;
    #[allow(clippy::panic)]
    fn index(&self, i: usize) -> &T {
        match self.get(i) {
            Some(v) => v,
            None => panic!("ChunkVec: index {i} out of range"),
        }
    }
}

impl<T: Clone + PartialEq> PartialEq for ChunkVec<T> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().eq(other.iter())
    }
}

impl<T: Clone + Eq> Eq for ChunkVec<T> {}

/// An iterator over a [`ChunkVec`], from both ends; one walk down per leaf.
pub(crate) struct VIter<'a, T> {
    v: &'a ChunkVec<T>,
    front: usize,
    back: usize,
    /// The leaf number and leaf the front (back) is in.
    f: (usize, &'a [T]),
    b: (usize, &'a [T]),
}

impl<'a, T> Iterator for VIter<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<&'a T> {
        if self.front >= self.back {
            return None;
        }
        let i = self.front;
        if self.f.0 != i >> VBITS {
            self.f = (i >> VBITS, self.v.leaf(i)?);
        }
        self.front += 1;
        self.f.1.get(i & VMASK)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.back.saturating_sub(self.front);
        (n, Some(n))
    }
}

impl<T> DoubleEndedIterator for VIter<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        let i = self.back;
        if self.b.0 != i >> VBITS {
            self.b = (i >> VBITS, self.v.leaf(i)?);
        }
        self.b.1.get(i & VMASK)
    }
}

impl<T> ExactSizeIterator for VIter<'_, T> {}

// ---------------------------------------------------------------------------------------
// test-only checks
