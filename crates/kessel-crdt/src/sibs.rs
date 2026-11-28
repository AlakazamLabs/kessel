//! - **Many**: up to [`T`] in a vector, as before;
//! - **Tree**: past [`T`], a persistent counted B+tree of `Arc`'d nodes ([`SibTree`]): leaves of at
//!   most [`LEAF`] IDs, inner nodes of at most [`FAN`] children, each child with its subtree's first
//!   ID and count. A clone is one `Arc`; the first write after one copies its path only, O(log L)
//!   nodes of bounded size (no copy of the whole list, which a staged `Doc::apply` made before).
//!
//! **Order.** Nothing here compares siblings: the order is the caller's (Def. 6 on the right, by ID
//! on the left), and a search takes it as a predicate that holds on a prefix ([`Sibs::search`]).
//! Inserts and removals are by index. So the sequence is exactly the vector the list replaced.
//!
//! **Cost.** Every operation is O(log L): a search makes at most ⌈log₂ m⌉ probes per inner node
//! of m children, then a binary search of one leaf; an insert or removal walks one path by count,
//! copying it when shared, and splits at most one node per level. A split on the tree's outer
//! spine at the list's own end (or start) moves only the new item, so a list built in order fills
//! its nodes; every other split is in half.
//!
//! **Heap.** [`Sibs::heap`] is exact by structure, as cmap's counters: every node's `Arc` allocation
//! (two counts and the node) and its vector's capacity, whether or not a clone shares it; a copied
//! node keeps its capacity. [`Sibs::check`] recounts it.
//!
//! - *Node sizes.* A leaf is at most 16 + 32 + 16 x 65 = 1088 bytes: an `Arc`'s counts, the node,
//!   and a capacity grown in [`STEP`]s, never past `LEAF + 1`. An inner node is at most 16 + 32 +
//!   32 x 33 = 1104: the same, with `FAN + 1` children of 32 bytes.
//! - *The spine.* The tree's first path and its last path (the outer spine) hold at most two nodes
//!   per level: two leaves and two inner nodes on each of the `D` inner levels, so at most
//!   `C = 2 x 1088 + 2 x 1104 x D` bytes, whatever their fill.
//! - *Inserts only.* A split off the spine is in half (`cut`), so a leaf off the spine holds at
//!   least 32 IDs and an inner node off it at least 16 children (a node never shrinks without a
//!   removal). An inner node off the spine costs at most 1104 / 16 = 69 bytes per child; its
//!   children are off the spine too, so the inner levels cost at most 69 x (1 + 1/16 + ...) = 73.6
//!   bytes per leaf off the spine, at most n / 32 of them. In all at most `(1088 + 73.6) / 32 =
//!   36.3` bytes per sibling, plus `C`.
//! - *After removals.* Only collapse removes, and rule C and rule A admit no new child on a side
//!   that lost one, so no insert follows a removal until the tree is built again. A removal grows
//!   no node, so the bytes stay at most the peak's, `36.3 peak + C`; and a tree under half its
//!   peak count is built again, full (`SibTree::remove`). So at most `2 x 36.3 = 72.6` bytes per
//!   sibling left, plus `C`. `tests/sib_fill_release.rs` measures the worst fills.
//! - *The rebuild's cost.* It copies the `len` IDs left. The peak was reached by inserts, and only
//!   removals followed it, so at least `peak - len > len` removals came since the last build: at
//!   most one ID copied per removal, amortized, each removal already O(log L). It runs only under
//!   `Engine::set_stable` (collapse, `RootText::remove_kid`), never under `check_update` or
//!   `apply`: off the door's path, so in no walk charge. Its trigger reads two counts, `len` and
//!   `peak`, never bytes or the tree's shape: replicas whose list saw the same inserts and the
//!   same removals since its last build rebuild alike (the fill row's `REBUILD-ALIKE` line).

use std::mem::size_of;
use std::sync::Arc;

use crate::graph::RawId;

pub(crate) const T: usize = 8;
/// Most IDs per leaf.
const LEAF: usize = 64;
/// Most children per inner node.
const FAN: usize = 32;
/// A leaf's capacity grows in steps of this many IDs.
const STEP: usize = 8;

/// An `Arc`'s own allocation beyond its value: the strong and weak counts.
const ARC_HDR: u64 = 16;

/// A parent's explicit children on one side, in sibling order.
#[derive(Debug)]
pub(crate) enum Sibs {
    One(RawId),
    Many(Vec<RawId>),
    Tree(Box<SibTree>),
}

/// No siblings (what `kids` reads for a parent with none).
pub(crate) static NONE: Sibs = Sibs::Many(Vec::new());

impl Clone for Sibs {
    fn clone(&self) -> Self {
        match self {
            Sibs::One(x) => Sibs::One(*x),
            Sibs::Many(w) => {
                bench_count!(RopeSibCopy, w.len());
                let mut v = Vec::with_capacity(w.capacity());
                v.extend_from_slice(w);
                Sibs::Many(v)
            }
            // a box of one `Arc`: its nodes are copied only on a later write, and only on its path
            Sibs::Tree(t) => Sibs::Tree(t.clone()),
        }
    }
}

impl PartialEq for Sibs {
    fn eq(&self, o: &Sibs) -> bool {
        self.len() == o.len() && self.iter().eq(o.iter())
    }
}

impl Eq for Sibs {}

impl Sibs {
    pub(crate) fn len(&self) -> usize {
        match self {
            Sibs::One(_) => 1,
            Sibs::Many(v) => v.len(),
            Sibs::Tree(t) => t.len as usize,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The sibling at `i`.
    pub(crate) fn get(&self, i: usize) -> Option<RawId> {
        match self {
            Sibs::One(x) => (i == 0).then_some(*x),
            Sibs::Many(v) => v.get(i).copied(),
            Sibs::Tree(t) => t.get(i as u64),
        }
    }

    pub(crate) fn first(&self) -> Option<RawId> {
        self.get(0)
    }

    pub(crate) fn last(&self) -> Option<RawId> {
        self.len().checked_sub(1).and_then(|i| self.get(i))
    }

    /// The siblings in order.
    pub(crate) fn iter(&self) -> SibIter<'_> {
        match self {
            Sibs::One(x) => SibIter::Slice(std::slice::from_ref(x).iter()),
            Sibs::Many(v) => SibIter::Slice(v.iter()),
            Sibs::Tree(t) => SibIter::Tree(TreeIter::new(t)),
        }
    }

    pub(crate) fn to_vec(&self) -> Vec<RawId> {
        self.iter().collect()
    }

    /// The first index at which `before` is false (`before` true on a prefix, false after it):
    /// the binary search of the vector, or the tree's descent. `before` sees each probe.
    pub(crate) fn search<E>(
        &self,
        mut before: impl FnMut(RawId) -> Result<bool, E>,
    ) -> Result<usize, E> {
        match self {
            Sibs::One(x) => Ok(usize::from(before(*x)?)),
            Sibs::Many(v) => {
                let (mut lo, mut hi) = (0usize, v.len());
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if before(v[mid])? {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                Ok(lo)
            }
            Sibs::Tree(t) => t.search(before).map(|i| i as usize),
        }
    }

    /// [`Sibs::search`] with an infallible predicate.
    pub(crate) fn partition_point(&self, mut before: impl FnMut(RawId) -> bool) -> usize {
        match self.search(|x| Ok::<bool, std::convert::Infallible>(before(x))) {
            Ok(i) => i,
            Err(e) => match e {},
        }
    }

    /// `n` at index `i` (at most the length): past [`T`] siblings the list is a tree.
    pub(crate) fn insert(&mut self, i: usize, n: RawId) {
        match self {
            Sibs::One(x) => {
                let mut v = Vec::with_capacity(2);
                v.push(*x);
                v.insert(i.min(1), n);
                *self = Sibs::Many(v);
            }
            Sibs::Many(v) => {
                let i = i.min(v.len());
                if v.len() < T || false {
                    v.insert(i, n);
                } else {
                    let mut all = Vec::with_capacity(v.len() + 1);
                    all.extend_from_slice(&v[..i]);
                    all.push(n);
                    all.extend_from_slice(&v[i..]);
                    *self = Sibs::Tree(Box::new(SibTree::build(&all)));
                }
            }
            Sibs::Tree(t) => {
                let i = (i as u64).min(t.len);
                t.insert(i, n);
            }
        }
    }

    /// Remove the sibling at `i`; `false` when none is left (the caller drops the entry).
    pub(crate) fn remove_at(&mut self, i: usize) -> bool {
        match self {
            Sibs::One(_) => i != 0,
            Sibs::Many(v) => {
                if i < v.len() {
                    v.remove(i);
                }
                !v.is_empty()
            }
            Sibs::Tree(t) => {
                if (i as u64) < t.len {
                    t.remove(i as u64);
                }
                if t.len as usize <= T {
                    let v = t.to_vec();
                    let keep = !v.is_empty();
                    *self = Sibs::Many(v);
                    return keep;
                }
                true
            }
        }
    }

    /// Remove `n` wherever it is, by a scan (a fallback the callers count; never the indexed
    /// path's answer): `false` when none is left.
    pub(crate) fn remove_scan(&mut self, n: RawId) -> bool {
        match self.iter().position(|x| x == n) {
            Some(i) => self.remove_at(i),
            None => !self.is_empty(),
        }
    }

    /// Its own heap: the vector's capacity (none inline), or the tree's nodes.
    pub(crate) fn heap(&self) -> u64 {
        match self {
            Sibs::One(_) => 0,
            Sibs::Many(v) => (v.capacity() * size_of::<RawId>()) as u64,
            // the nodes and the box
            Sibs::Tree(t) => t.heap + size_of::<SibTree>() as u64,
        }
    }
}

/// The siblings in order.
pub(crate) enum SibIter<'a> {
    Slice(std::slice::Iter<'a, RawId>),
    Tree(TreeIter<'a>),
}

impl Iterator for SibIter<'_> {
    type Item = RawId;

    fn next(&mut self) -> Option<RawId> {
        match self {
            SibIter::Slice(s) => s.next().copied(),
            SibIter::Tree(t) => t.next(),
        }
    }
}

// ---------------------------------------------------------------------------------------
// the tree

#[derive(Debug)]
enum Node {
    Leaf(Vec<RawId>),
    Inner(Vec<Kid>),
}

/// A child of an inner node: its subtree's first ID and count, and the subtree.
#[derive(Clone, Debug)]
struct Kid {
    first: RawId,
    len: u64,
    node: Arc<Node>,
}

/// A copy keeps the vector's capacity, as cmap's nodes do: the heap never depends on whether a
/// clone was alive.
impl Clone for Node {
    fn clone(&self) -> Node {
        match self {
            Node::Leaf(v) => {
                bench_count!(RopeSibCopy, v.len());
                bench_count!(SibTreeCopy, v.len());
                let mut w = Vec::with_capacity(v.capacity());
                w.extend_from_slice(v);
                Node::Leaf(w)
            }
            Node::Inner(k) => {
                bench_count!(SibTreeCopy, k.len());
                let mut w = Vec::with_capacity(k.capacity());
                w.extend(k.iter().cloned());
                Node::Inner(w)
            }
        }
    }
}

impl Node {
    /// Its allocation: the `Arc` (counts and node) and the vector's capacity.
    fn heap(&self) -> u64 {
        let cap = match self {
            Node::Leaf(v) => v.capacity() * size_of::<RawId>(),
            Node::Inner(k) => k.capacity() * size_of::<Kid>(),
        };
        ARC_HDR + (size_of::<Node>() + cap) as u64
    }

    fn first(&self) -> Option<RawId> {
        match self {
            Node::Leaf(v) => v.first().copied(),
            Node::Inner(k) => k.first().map(|x| x.first),
        }
    }

    fn len(&self) -> u64 {
        match self {
            Node::Leaf(v) => v.len() as u64,
            Node::Inner(k) => k.iter().map(|x| x.len).sum(),
        }
    }
}

/// Room for one more item in a node of at most `most` (then split): its capacity in steps of
/// [`STEP`], never past `most + 1` (a leaf's IDs, an inner node's children).
fn room<X>(v: &mut Vec<X>, most: usize) {
    if v.len() == v.capacity() {
        let want = (v.len() + STEP).min(most + 1);
        v.reserve_exact(want.saturating_sub(v.len()).max(1));
    }
}

/// A leaf holding `ids`, its capacity rounded up to a [`STEP`].
fn leaf_of(ids: &[RawId]) -> Vec<RawId> {
    let mut v = Vec::with_capacity(ids.len().div_ceil(STEP) * STEP);
    v.extend_from_slice(ids);
    v
}

/// `node` as a child (`None`: an empty node, which no tree keeps).
fn kid_of(node: Node) -> Option<Kid> {
    Some(Kid {
        first: node.first()?,
        len: node.len(),
        node: Arc::new(node),
    })
}

/// Which outer spine a node is on: `lo` the tree's first path, `hi` its last.
#[derive(Clone, Copy)]
struct Spine {
    lo: bool,
    hi: bool,
}

/// Where an overfull node of `len` items splits, the new item at `at`: past it when it is last on
/// the last path (the list's end: the left node stays full), before it when it is first on the
/// first path, else in half (so every node off the spine is at least half full).
fn cut(len: usize, at: usize, sp: Spine) -> usize {
    if sp.hi && at + 1 == len {
        at
    } else if sp.lo && at == 0 {
        1
    } else {
        len / 2
    }
}

/// A heap change, applied to the tree's counter at the end of an operation.
type Delta = i64;

fn signed(x: u64) -> Delta {
    Delta::try_from(x).unwrap_or(Delta::MAX)
}

/// Insert `n` at `i` in `node`'s subtree; the new right sibling node when it split.
fn insert_in(node: &mut Arc<Node>, i: u64, n: RawId, sp: Spine, heap: &mut Delta) -> Option<Kid> {
    bench_count!(SibTreeVisit, 1u64);
    match Arc::make_mut(node) {
        Node::Leaf(v) => {
            let at = (i as usize).min(v.len());
            let cap = v.capacity();
            room(v, LEAF);
            v.insert(at, n);
            *heap += signed(((v.capacity() - cap) * size_of::<RawId>()) as u64);
            if v.len() <= LEAF {
                return None;
            }
            let c = cut(v.len(), at, sp);
            bench_count!(SibTreeSplit, v.len() - c);
            let right = leaf_of(&v[c..]);
            v.truncate(c);
            let k = kid_of(Node::Leaf(right))?;
            *heap += signed(k.node.heap());
            Some(k)
        }
        Node::Inner(ks) => {
            let (mut j, mut off) = (0usize, 0u64);
            while j + 1 < ks.len() && i > off + ks[j].len {
                off += ks[j].len;
                j += 1;
            }
            let local = i - off;
            let down = Spine {
                lo: sp.lo && j == 0,
                hi: sp.hi && j + 1 == ks.len(),
            };
            let split = insert_in(&mut ks[j].node, local, n, down, heap);
            ks[j].len += 1;
            if let Some(f) = ks[j].node.first() {
                ks[j].first = f;
            }
            let k = split?;
            ks[j].len -= k.len;
            let cap = ks.capacity();
            room(ks, FAN);
            ks.insert(j + 1, k);
            *heap += signed(((ks.capacity() - cap) * size_of::<Kid>()) as u64);
            if ks.len() <= FAN {
                return None;
            }
            let c = cut(ks.len(), j + 1, sp);
            bench_count!(SibTreeSplit, ks.len() - c);
            let right: Vec<Kid> = ks.drain(c..).collect();
            let k = kid_of(Node::Inner(right))?;
            *heap += signed(k.node.heap());
            Some(k)
        }
    }
}

/// The heap of `node`'s whole subtree.
fn subtree_heap(node: &Node) -> u64 {
    match node {
        Node::Leaf(_) => node.heap(),
        Node::Inner(ks) => node.heap() + ks.iter().map(|k| subtree_heap(&k.node)).sum::<u64>(),
    }
}

/// Remove the ID at `i` from `node`'s subtree; whether the node is now empty.
fn remove_in(node: &mut Arc<Node>, i: u64, heap: &mut Delta) -> bool {
    bench_count!(SibTreeVisit, 1u64);
    match Arc::make_mut(node) {
        Node::Leaf(v) => {
            if (i as usize) < v.len() {
                v.remove(i as usize);
            }
            v.is_empty()
        }
        Node::Inner(ks) => {
            let (mut j, mut off) = (0usize, 0u64);
            while j + 1 < ks.len() && i >= off + ks[j].len {
                off += ks[j].len;
                j += 1;
            }
            if remove_in(&mut ks[j].node, i - off, heap) {
                let gone = ks.remove(j);
                *heap -= signed(gone.node.heap());
            } else {
                ks[j].len -= 1;
                if let Some(f) = ks[j].node.first() {
                    ks[j].first = f;
                }
            }
            ks.is_empty()
        }
    }
}

/// The persistent B+tree past [`T`] siblings: a clone is one `Arc`.
#[derive(Clone, Debug)]
pub(crate) struct SibTree {
    root: Arc<Node>,
    len: u64,
    /// The nodes' heap (see the module note), kept as they change.
    heap: u64,
    /// The most siblings it held since it was built (a tree under half of it is rebuilt).
    peak: u64,
}

impl SibTree {
    /// A tree of `ids`, in order: full leaves and full inner nodes.
    fn build(ids: &[RawId]) -> SibTree {
        let mut level: Vec<Kid> = ids
            .chunks(LEAF)
            .filter_map(|c| kid_of(Node::Leaf(leaf_of(c))))
            .collect();
        while level.len() > 1 {
            let mut up = Vec::with_capacity(level.len().div_ceil(FAN));
            let mut rest = level.into_iter().peekable();
            while rest.peek().is_some() {
                let group: Vec<Kid> = rest.by_ref().take(FAN).collect();
                up.extend(kid_of(Node::Inner(group)));
            }
            level = up;
        }
        let root = level
            .pop()
            .map_or_else(|| Arc::new(Node::Leaf(Vec::new())), |k| k.node);
        let heap = subtree_heap(&root);
        SibTree {
            root,
            len: ids.len() as u64,
            heap,
            peak: ids.len() as u64,
        }
    }

    fn get(&self, mut i: u64) -> Option<RawId> {
        let mut node = &*self.root;
        loop {
            bench_count!(SibTreeVisit, 1u64);
            match node {
                Node::Leaf(v) => return v.get(i as usize).copied(),
                Node::Inner(ks) => {
                    let mut j = 0usize;
                    while i >= ks.get(j)?.len {
                        i -= ks[j].len;
                        j += 1;
                    }
                    node = &ks[j].node;
                }
            }
        }
    }

    fn search<E>(&self, mut before: impl FnMut(RawId) -> Result<bool, E>) -> Result<u64, E> {
        let mut node = &*self.root;
        let mut off = 0u64;
        loop {
            bench_count!(SibTreeVisit, 1u64);
            match node {
                Node::Leaf(v) => {
                    let (mut lo, mut hi) = (0usize, v.len());
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        if before(v[mid])? {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    return Ok(off + lo as u64);
                }
                Node::Inner(ks) => {
                    // the first child past the first whose first ID isn't before: the answer is in
                    // the child before it (or at its end)
                    let (mut lo, mut hi) = (1usize, ks.len());
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        if before(ks[mid].first)? {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    off += ks[..lo - 1].iter().map(|k| k.len).sum::<u64>();
                    node = &ks[lo - 1].node;
                }
            }
        }
    }

    fn insert(&mut self, i: u64, n: RawId) {
        let mut heap: Delta = 0;
        let top = Spine { lo: true, hi: true };
        if let Some(k) = insert_in(&mut self.root, i, n, top, &mut heap) {
            let old = Arc::clone(&self.root);
            let first = old.first().unwrap_or(n);
            let left = Kid {
                first,
                len: self.len + 1 - k.len,
                node: old,
            };
            let root = Node::Inner(vec![left, k]);
            heap += signed(root.heap());
            self.root = Arc::new(root);
        }
        self.len += 1;
        self.peak = self.peak.max(self.len);
        self.heap = self.heap.saturating_add_signed(heap);
    }

    fn remove(&mut self, i: u64) {
        let mut heap: Delta = 0;
        if remove_in(&mut self.root, i, &mut heap) {
            heap -= signed(self.root.heap());
            self.root = Arc::new(Node::Leaf(Vec::new()));
            heap += signed(self.root.heap());
        }
        self.len = self.len.saturating_sub(1);
        // a root with one child gives way to it
        loop {
            let next = match &*self.root {
                Node::Inner(ks) if ks.len() == 1 => Arc::clone(&ks[0].node),
                _ => break,
            };
            heap -= signed(self.root.heap());
            self.root = next;
        }
        self.heap = self.heap.saturating_add_signed(heap);
        // a tree under half its peak is built again, full (its bytes
        // per sibling then at most twice an insert-only tree's; the module note). Off the door's
        // path: only collapse removes (`RootText::remove_kid`, from `Engine::set_stable`).
        // (a test-only bug: it never is)
        if self.len.saturating_mul(2) < self.peak && !false {
            bench_count!(SibTreeRebuild, self.len);
            *self = SibTree::build(&self.to_vec());
        }
    }

    fn to_vec(&self) -> Vec<RawId> {
        TreeIter::new(self).collect()
    }
}

/// An inner node's children and the next one to visit.
type Frame<'a> = (&'a [Kid], usize);

/// The tree's siblings in order: a stack of [`Frame`]s and the current leaf.
pub(crate) struct TreeIter<'a> {
    stack: Vec<Frame<'a>>,
    leaf: std::slice::Iter<'a, RawId>,
}

impl<'a> TreeIter<'a> {
    fn new(t: &'a SibTree) -> TreeIter<'a> {
        let mut it = TreeIter {
            stack: Vec::new(),
            leaf: [].iter(),
        };
        it.descend(&t.root);
        it
    }

    /// Down `node`'s first children to its first leaf.
    fn descend(&mut self, mut node: &'a Node) {
        loop {
            match node {
                Node::Leaf(v) => {
                    self.leaf = v.iter();
                    return;
                }
                Node::Inner(ks) => {
                    self.stack.push((ks.as_slice(), 1));
                    match ks.first() {
                        Some(k) => node = &k.node,
                        None => return,
                    }
                }
            }
        }
    }
}

impl Iterator for TreeIter<'_> {
    type Item = RawId;

    fn next(&mut self) -> Option<RawId> {
        loop {
            if let Some(x) = self.leaf.next() {
                return Some(*x);
            }
            let (ks, j) = self.stack.pop()?;
            if let Some(k) = ks.get(j) {
                self.stack.push((ks, j + 1));
                self.descend(&k.node);
            }
        }
    }
}
