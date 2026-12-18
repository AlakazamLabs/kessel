//! Movable-list and map roots on the core (crate-private; `engine::Doc` is their public face).
//! Semantics of record:
//! `kessel_crdt_model::{mlist, list, map}` and `kessel_crdt_reg`, composed from the same two layers, and
//! replayed against them by the property tests:
//!
//! - **the order layer** ([`Slots`]): one FugueMax list of *slots* per list root. A slot is the
//!   ID of an insert or a move and is never removed. It is the reference model's Fugue tree
//!   (`kessel_crdt_order::tree`, Algorithm 1 with Def. 6) computed locally, as `rope` does for text:
//!   a new node's place in the list follows from its parent and its sibling index;
//! - **the register layer** ([`Elem`], [`KeyW`]): per element, the winning position and value
//!   writes (max by `(lamport, agent)`) and the element's existence ops; per map key, the
//!   winning write. The existence read is `kessel_crdt_reg::read`'s rule on the element's deletes,
//!   undels and drops, with **covers** (a delete causally before an undel) taken from the event
//!   graph's happened-before relation, both ways round.
//!
//! - every register is a maximum over a set (position, value, map key: the highest
//!   `(lamport, agent)` write), which an arrival in any order computes the same;
//! - existence is *recomputed* from the element's existence-op sets on every read
//!   ([`Elem::existence`]), and a delete's "covered" flag is set when either the delete or the
//!   undel covering it arrives (whichever is second asks the graph whether the delete
//!   happened before the undel). So a late arrival is evaluated against its causal relation to
//!   what is held, never applied as an increment to the current state. The planted bug
//!   `IncrementalApply` does the latter (existence = the effect of the last arrival) and the
//!   property tests must catch it.
//! - the slot order is the Fugue tree, whose order is independent of delivery order (Thm 9).
//!
//! The view is the one place both layers meet: a slot is shown iff it is its element's winning
//! position and the element is live.
//!
//! **Keys.** An element also carries its insert's key.
//! Listings (`list`, `hidden`, `places`) show
//! every element, so a duplicated key appears twice and the applied stream's indices stay the
//! visible list's.

use std::collections::{BTreeMap, BTreeSet};

use crate::cmap::ChunkMap;
use crate::kmap::KMap;
use crate::slotseq::{SlotSeq, TourAt};
use std::sync::Arc;

use crate::graph::causal::View;
use crate::graph::{Graph, RawId};
use crate::refusal::{codes, Code, Refusal};
use crate::schema::RootKind;
use crate::structured::{
    Effect, ElemState, Existence, Facet, Key, LeftChain, ListApplied, ListOpKind, MapApplied,
    Value, LEFT_CHAIN_CAP,
};
use crate::EventId;

type R<T> = Result<T, Refusal>;

/// the checkpoint sections of list and map roots (export, import, the oracle).
pub(crate) mod ckpt;

/// `(key, agent)`: the LWW order. For a register write (list insert, move,
/// set; every map write) the key is its LWW key: its event's lamport for an inline write, kept
/// from its author for a re-based one (`Segment::lww_delta`); for an existence op (delete,
/// undel, drop) it is the event's lamport. Registers compare `(stamp, id)`, so the order is
/// `(key, agent, seq)`: total even if an author gives two writes one key.
pub(crate) type Stamp = (u64, u64);

/// The tree root as a parent (agent 0 is never an agent).
const ROOT: RawId = RawId::new(0, 0);

fn bug(name: &'static str) -> Refusal {
    Refusal::Invariant { name }
}

fn eid(id: RawId) -> R<EventId> {
    crate::bridge::event_id(id)
}

// ---------------------------------------------------------------------------------------
// the order layer: slots in a Fugue tree

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum KSide {
    Left,
    Right,
}

#[derive(Clone, Debug)]
struct Node {
    /// The right origin; [`ROOT`], which is no slot's ID: the end.
    ro: RawId,
    kids: Kids,
}

/// A slot's children. Most slots have none, or one on one side.
#[derive(Clone, Debug, Default)]
enum Kids {
    #[default]
    None,
    Left(RawId),
    Right(RawId),
    Many(Box<Sides>),
}

/// The children of a slot with more than one, in sibling order on each side.
#[derive(Clone, Debug, Default)]
struct Sides {
    left: Ids,
    right: Ids,
}

impl Node {
    fn new(ro: Option<RawId>) -> Node {
        Node {
            ro: ro.unwrap_or(ROOT),
            kids: Kids::None,
        }
    }

    /// The right origin (`None`: the end).
    fn ro(&self) -> Option<RawId> {
        (self.ro != ROOT).then_some(self.ro)
    }

    fn left(&self) -> &[RawId] {
        match &self.kids {
            Kids::Left(x) => std::slice::from_ref(x),
            Kids::Many(s) => &s.left,
            _ => &[],
        }
    }

    fn right(&self) -> &[RawId] {
        match &self.kids {
            Kids::Right(x) => std::slice::from_ref(x),
            Kids::Many(s) => &s.right,
            _ => &[],
        }
    }

    /// Child `x` put in at index `at` of its side (the end when past it). The bytes the node's
    /// heap grew by.
    fn insert(&mut self, side: KSide, at: usize, x: RawId) -> u64 {
        let before = self.heap();
        let mut s = match std::mem::take(&mut self.kids) {
            Kids::None => {
                self.kids = match side {
                    KSide::Left => Kids::Left(x),
                    KSide::Right => Kids::Right(x),
                };
                return 0;
            }
            Kids::Left(y) => Box::new(Sides {
                left: Ids::One(y),
                right: Ids::None,
            }),
            Kids::Right(y) => Box::new(Sides {
                left: Ids::None,
                right: Ids::One(y),
            }),
            Kids::Many(s) => s,
        };
        match side {
            KSide::Left => s.left.insert(at, x),
            KSide::Right => s.right.insert(at, x),
        };
        self.kids = Kids::Many(s);
        self.heap().saturating_sub(before)
    }

    /// The heap held.
    fn heap(&self) -> u64 {
        match &self.kids {
            Kids::Many(s) => std::mem::size_of::<Sides>() as u64 + s.left.heap() + s.right.heap(),
            _ => 0,
        }
    }
}

/// A short list of IDs in order: none or one held in place, more in a vector. Most slots have at
/// most one child on a side, and most keys one element.
#[derive(Clone, Default)]
enum Ids {
    #[default]
    None,
    One(RawId),
    Many(Vec<RawId>),
}

impl Ids {
    /// `x` put in at index `at` (the end when past it). The bytes the list's heap grew by.
    fn insert(&mut self, at: usize, x: RawId) -> u64 {
        match self {
            Ids::None => {
                *self = Ids::One(x);
                0
            }
            Ids::One(y) => {
                *self = Ids::Many(if at == 0 { vec![x, *y] } else { vec![*y, x] });
                self.heap()
            }
            Ids::Many(v) => {
                let cap = v.capacity();
                v.insert(at.min(v.len()), x);
                ((v.capacity() - cap) * std::mem::size_of::<RawId>()) as u64
            }
        }
    }

    /// The heap held.
    fn heap(&self) -> u64 {
        match self {
            Ids::Many(v) => (v.capacity() * std::mem::size_of::<RawId>()) as u64,
            _ => 0,
        }
    }
}

impl std::ops::Deref for Ids {
    type Target = [RawId];
    fn deref(&self) -> &[RawId] {
        match self {
            Ids::None => &[],
            Ids::One(x) => std::slice::from_ref(x),
            Ids::Many(v) => v,
        }
    }
}

impl std::fmt::Debug for Ids {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// A list placement's budget for one update (as the text layer's `RootText::walk` and
/// `walk_cap`): every step of a placement (a sibling compared in the binary search, a lookup
/// in the tour, and the shift of a long sibling list, one step per 64 siblings) is counted as
/// it runs, and past `cap` (0: none, as outside `Doc::apply`) the update is over budget
/// (E960), refused before the placement goes on. A placement is O(log n) steps since the tour
/// (`slotseq`), so the cap is the safety net: only a hostile update (very many ops on a very
/// wide sibling list) reaches it. Every step counted is a function of the tree, never
/// of the order labels (which are local), so every replica with one state counts the same.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PlaceWalk {
    pub(crate) steps: u64,
    pub(crate) cap: u64,
}

impl PlaceWalk {
    /// Count `k` steps.
    pub(crate) fn step(&mut self, k: u64) -> R<()> {
        self.steps = self.steps.saturating_add(k);
        if self.cap != 0 && self.steps > self.cap {
            return Err(Refusal::Budget {
                needed: self.steps,
                spent: crate::refusal::WorkSpent::ZERO,
            });
        }
        Ok(())
    }
}

/// One list root's slot order: every slot ever made, in FugueMax order, and which are shown.
#[derive(Clone, Debug)]
pub(crate) struct Slots {
    nodes: ChunkMap<RawId, Node>,
    /// The nodes' child vectors' bytes, by difference (`Slots::heap_bytes`).
    child_bytes: u64,
    /// The tree's Euler tour (every slot's slot token, open and close tokens once it has
    /// children), whose slot tokens are
    /// every slot in list order (tombstones included), and which are shown: O(log n) queries
    /// and placements (`slotseq`).
    seq: SlotSeq,
    pub(crate) plain_fugue: bool,
}

impl Default for Slots {
    fn default() -> Self {
        let mut nodes = ChunkMap::new();
        nodes.insert(ROOT, Node::new(None));
        Slots {
            nodes,
            child_bytes: 0,
            seq: SlotSeq::default(),
            plain_fugue: false,
        }
    }
}

impl Slots {
    pub(crate) fn has(&self, s: RawId) -> bool {
        s != ROOT && self.nodes.contains_key(&s)
    }

    fn pos(&self, s: RawId) -> R<usize> {
        self.seq.index_of(s).ok_or(bug("a slot outside the order"))
    }

    pub(crate) fn next_after(&self, left: Option<RawId>) -> R<Option<RawId>> {
        Ok(match left {
            None => self.seq.first(),
            Some(l) => self.seq.next(l).ok_or(bug("a slot outside the order"))?,
        })
    }

    /// The slot before `s` (tombstones included), `None` at the start.
    pub(crate) fn prev_before(&self, s: RawId) -> R<Option<RawId>> {
        self.seq.prev(s).ok_or(bug("a slot outside the order"))
    }

    /// The last slot.
    pub(crate) fn last(&self) -> Option<RawId> {
        self.seq.last()
    }

    /// Generation (Algorithm 1 lines 23-28): the placement of a new slot just after `left`.
    pub(crate) fn placement(
        &self,
        left: Option<RawId>,
    ) -> R<(Option<RawId>, Option<RawId>, KSide)> {
        let right = self.next_after(left)?;
        let has_right = self
            .nodes
            .get(&left.unwrap_or(ROOT))
            .is_some_and(|n| !n.right().is_empty());
        if has_right {
            // Thm 1's proof: the right origin is then a descendant of left, so an element
            right.ok_or(bug("a left child of the end (Thm 1)"))?;
            Ok((left, right, KSide::Left))
        } else {
            Ok((left, right, KSide::Right))
        }
    }

    fn cmp_ro(&self, a: Option<RawId>, b: Option<RawId>) -> R<std::cmp::Ordering> {
        let p = |x: Option<RawId>| -> R<usize> {
            match x {
                None => Ok(usize::MAX),
                Some(s) => self.pos(s),
            }
        };
        Ok(p(a)?.cmp(&p(b)?))
    }

    /// Whether new slot `id` (right origin `right`, on `side`) goes before sibling `s`: left
    /// siblings by ID; right siblings by their right origins' positions, the later first, then
    /// by ID (Def. 6; by ID alone under the planted `PlainFugue`).
    fn goes_before(&self, id: RawId, right: Option<RawId>, side: KSide, s: RawId) -> R<bool> {
        Ok(match side {
            KSide::Left => id < s,
            KSide::Right if self.plain_fugue => id < s,
            KSide::Right => {
                let so = self.nodes.get(&s).ok_or(bug("a sibling"))?.ro();
                match self.cmp_ro(right, so)? {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Equal => id < s,
                    std::cmp::Ordering::Less => false,
                }
            }
        })
    }

    /// The new slot's index among `sibs` (Def. 6's sibling order, [`Slots::goes_before`]): a
    /// binary search, one step per comparison. The order is fixed (a sibling's key, its right
    /// origin's position and its ID, never changes relative to another's: positions never
    /// reorder), so `sibs` is sorted by it and "goes before" is false and then true along it;
    /// the first sibling it goes before is the linear scan's.
    fn sibling_index(
        &self,
        sibs: &[RawId],
        id: RawId,
        right: Option<RawId>,
        side: KSide,
        walk: &mut PlaceWalk,
    ) -> R<usize> {
        span!(StructSibScan);
        let (mut lo, mut hi) = (0, sibs.len());
        while lo < hi {
            span!(StructSibStep);
            if false {
                walk.step(1)?;
            }
            let mid = lo + (hi - lo) / 2;
            if self.goes_before(id, right, side, *sibs.get(mid).ok_or(bug("a sibling"))?)? {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Ok(lo)
    }

    /// Integration (Algorithm 1 lines 30-38, Def. 6 for right children): `id` with left origin
    /// `left`, right origin `right` and side `side` (the parent follows: a right child's is its
    /// left origin or the root, a left child's its right origin). The caller has checked the
    /// origins are slots of this order.
    ///
    /// The new slot's place in the list is the in-order walk's, found in the tour (`slotseq`):
    /// a right child goes right after its left sibling's subtree (its close token, or its slot
    /// token if it has none) or, first, right after its parent's slot token (the root's is the
    /// start; a parent's first right child brings its close token); a left child right before
    /// its right sibling's subtree or, last, right before its parent's slot token (a first left
    /// child brings its parent's open token). O(log n) plus the sibling search, O(log n)
    /// comparisons.
    pub(crate) fn integrate(
        &mut self,
        id: RawId,
        elem: RawId,
        left: Option<RawId>,
        right: Option<RawId>,
        side: KSide,
        walk: &mut PlaceWalk,
    ) -> R<()> {
        if self.nodes.contains_key(&id) {
            return Err(bug("a slot integrated twice"));
        }
        let parent = match side {
            KSide::Right => left.unwrap_or(ROOT),
            KSide::Left => right.ok_or(bug("a left child of the end"))?,
        };
        let (at, width, before, after) = {
            span!(StructNodesGet);
            let n = self.nodes.get(&parent).ok_or(bug("a slot's parent"))?;
            let sibs = if side == KSide::Left {
                n.left()
            } else {
                n.right()
            };
            // the search's charge: its bound over the siblings (a function of the tree), up front
            if !false {
                walk.step(u64::from(usize::BITS - sibs.len().leading_zeros()))?;
            }
            let at = self.sibling_index(sibs, id, right, side, walk)?;
            (
                at,
                sibs.len(),
                sibs.get(at).copied(),
                at.checked_sub(1).and_then(|j| sibs.get(j)).copied(),
            )
        };
        bench_count!(ListIntegrate, width);
        // the sibling list's shift (a Vec insert: about 8 bytes moved per sibling), and the
        // lookup of the token the new tour goes beside
        walk.step(width as u64 / 64)?;
        walk.step(1)?;
        let at_tok = match side {
            KSide::Right => match after {
                Some(s) => TourAt::AfterSubtree(s),
                None if parent == ROOT => TourAt::Start,
                None => TourAt::FirstRightOf(parent),
            },
            KSide::Left => match before {
                Some(s) => TourAt::BeforeSubtree(s),
                None => TourAt::LastLeftOf(parent),
            },
        };
        {
            span!(StructNodesPut);
            let n = phase!(StructNodesGetMut, self.nodes.get_mut(&parent))
                .ok_or(bug("a slot's parent"))?;
            self.child_bytes += n.insert(side, at, id);
            phase!(StructNodesInsert, self.nodes.insert(id, Node::new(right)));
        }
        span!(StructSeqInsert);
        self.seq
            .insert_tour(at_tok, id, elem)
            .ok_or(bug("a slot's anchor outside the order"))
    }

    /// Bytes held: the nodes' tree and child vectors, the tour's trees. O(1).
    pub(crate) fn heap_bytes(&self) -> u64 {
        self.nodes.heap_bytes() as u64 + self.child_bytes + self.seq.heap_bytes()
    }

    /// The child vectors' bytes, counted whole (a load).
    pub(crate) fn recount_children(&mut self) {
        self.child_bytes = self.nodes.iter().map(|(_, n)| n.heap()).sum();
    }

    /// The visible index of a shown slot.
    fn visible_index(&self, s: RawId) -> Option<usize> {
        self.seq.visible_index(s)
    }

    fn set_shown(&mut self, s: RawId, on: bool) {
        self.seq.set_shown(s, on)
    }

    fn set_placed(&mut self, s: RawId, on: bool) {
        self.seq.set_placed(s, on)
    }
}

// ---------------------------------------------------------------------------------------
// the register layer

/// The meter's bytes for an existence cache's set of `n` uncovered deletes (entries of a stamp and
/// an ID): the most a std B-tree of them can hold (`meter::bt_most`), so the budget meter never
/// under-counts it whatever order the deletes came in. An emptied set is replaced, so its root is
/// freed and 0 entries are 0 bytes. A release-build measurement checks it against the allocator.
pub(crate) fn uncovered_set_bytes(n: usize) -> u64 {
    crate::meter::bt_most(n, std::mem::size_of::<(Stamp, RawId)>())
}

/// An element's four maps of existence and restore writes, and the meter's bytes for each: the
/// most a std B-tree of its entries can hold (`meter::bt_most`), so the meter never under-counts
/// them. Each map only grows (an entry is inserted, a delete's covered flag set; none is removed),
/// so its root is never emptied after being allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ElemMap {
    /// `Elem::dels`: a delete's stamp and covered flag.
    Dels,
    /// `Elem::undels`: an undel's stamp and carried set (the set's own heap counted apart).
    Undels,
    /// `Elem::drops`: a drop's stamp.
    Drops,
    /// `Elem::restores`: the write a restoring write restores.
    Restores,
}

impl ElemMap {
    /// The map's entry bytes: its key (an ID) and its value.
    pub(crate) const fn entry(self) -> usize {
        std::mem::size_of::<RawId>()
            + match self {
                ElemMap::Dels => std::mem::size_of::<(Stamp, bool)>(),
                ElemMap::Undels => std::mem::size_of::<(Stamp, Box<[RawId]>)>(),
                ElemMap::Drops => std::mem::size_of::<Stamp>(),
                ElemMap::Restores => std::mem::size_of::<RawId>(),
            }
    }

    /// The bytes `Elem::own_heap` counts for this map at `len` entries.
    pub(crate) fn meter(self, len: usize) -> u64 {
        crate::meter::bt_most(len, self.entry())
    }
}

/// A write: its lamport and its ID. Its stamp is the lamport and the ID's agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Write {
    lam: u64,
    id: RawId,
}

impl Write {
    fn of((st, id): (Stamp, RawId)) -> Write {
        debug_assert_eq!(st.1, id.agent, "a write's stamp names its agent");
        Write { lam: st.0, id }
    }

    fn stamp(self) -> Stamp {
        (self.lam, self.id.agent)
    }

    fn get(self) -> (Stamp, RawId) {
        (self.stamp(), self.id)
    }

    /// A later write than the insert, boxed: most rows hold none (`None`: `w` is the insert).
    fn later(w: (Stamp, RawId), ins: (Stamp, RawId)) -> Option<Box<Write>> {
        (w != ins).then(|| Box::new(Write::of(w)))
    }
}

/// One list element: its key, its winning registers and its existence ops.
#[derive(Clone, Debug)]
pub(crate) struct Elem {
    pub(crate) key: Key,
    ins: Write,
    /// The winning move: its slot is its ID (`None`: the insert holds the position).
    pos: Option<Box<Write>>,
    /// The winning set (`None`: the insert holds the value).
    val: Option<Box<Write>>,
    value: Value,
    /// Its deletes, undels, drops and restoring writes.
    hist: Hist,
}

/// An element's existence ops and restoring writes. Most elements have none, most deleted ones
/// exactly one delete, held in the element itself, most dropped ones that and one drop, and an
/// undone delete leaves the delete and its undel: two small boxes. Anything else is the general
/// form. A history only grows, so its form is a function of what it holds ([`Full::small`]).
#[derive(Clone, Debug)]
enum Hist {
    /// Nothing: the element is live, its insert the holder.
    None,
    /// One delete no undel carries, and nothing else: the element is hidden.
    Del(Write),
    /// One delete no undel carries and one drop, and nothing else.
    Dropped(Box<Dropped>),
    /// One delete and one undel carrying exactly it, and nothing else but the undel's own
    /// `restores_write`: the element is live, the undel the holder.
    Undone(Box<Undone>),
    /// Anything else.
    Many(Box<Full>),
}

#[derive(Clone, Copy, Debug)]
struct Dropped {
    del: Write,
    drop: Write,
}

#[derive(Clone, Copy, Debug)]
struct Undone {
    del: Write,
    undel: Write,
    /// The write the undel restores ([`ROOT`], which is no write's ID: none named).
    restored: RawId,
}

/// A history in its general form.
#[derive(Clone, Debug, Default)]
struct Full {
    dels: BTreeMap<RawId, (Stamp, bool)>,
    /// Undels: stamp, and the deletes of this element it covers (carried in its content,
    /// sorted). Covering reads this set, never the causal past.
    undels: BTreeMap<RawId, (Stamp, Box<[RawId]>)>,
    /// Drops, by ID.
    drops: BTreeMap<RawId, Stamp>,
    /// The writes of this element that carry `restores_write`.
    restores: BTreeMap<RawId, RawId>,
    ex: ExCache,
}

/// What existence reads, kept as the element's existence ops arrive (the maps only grow, and a
/// delete's covered flag only turns on, so each is kept exactly). Every field is a function of
/// `dels`, `undels` and `drops`; `Full::ex_by_scan` recomputes it (tests).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ExCache {
    /// The highest drop.
    max_drop: Option<(Stamp, RawId)>,
    /// The highest undel.
    max_undel: Option<(Stamp, RawId)>,
    /// The highest undel whose carried set isn't empty.
    max_cov_undel: Option<(Stamp, RawId)>,
    uncovered: BTreeSet<(Stamp, RawId)>,
    /// The undels' carried IDs, in all.
    cover_ids: u64,
}

impl Hist {
    /// The one form of a history.
    fn of(
        dels: BTreeMap<RawId, (Stamp, bool)>,
        undels: BTreeMap<RawId, (Stamp, Box<[RawId]>)>,
        drops: BTreeMap<RawId, Stamp>,
        restores: BTreeMap<RawId, RawId>,
    ) -> Hist {
        let mut f = Full {
            dels,
            undels,
            drops,
            restores,
            ex: ExCache::default(),
        };
        f.small().unwrap_or_else(|| {
            f.ex = f.ex_by_scan();
            Hist::Many(Box::new(f))
        })
    }
}

impl Full {
    /// This history's small form, if it has one. O(1).
    fn small(&self) -> Option<Hist> {
        if self.dels.len().max(self.undels.len()) > 1
            || self.drops.len().max(self.restores.len()) > 1
        {
            return None;
        }
        let del = self
            .dels
            .first_key_value()
            .map(|(i, (st, c))| (Write::of((*st, *i)), *c));
        let drop = self
            .drops
            .first_key_value()
            .map(|(i, st)| Write::of((*st, *i)));
        let restored = self.restores.first_key_value();
        match (del, self.undels.first_key_value(), drop, restored) {
            (None, None, None, None) => Some(Hist::None),
            (Some((d, false)), None, None, None) => Some(Hist::Del(d)),
            (Some((del, false)), None, Some(drop), None) => {
                Some(Hist::Dropped(Box::new(Dropped { del, drop })))
            }
            (Some((del, true)), Some((u, (st, c))), None, r)
                if **c == [del.id] && r.is_none_or(|(w, _)| w == u) =>
            {
                Some(Hist::Undone(Box::new(Undone {
                    del,
                    undel: Write::of((*st, *u)),
                    restored: r.map_or(ROOT, |(_, x)| *x),
                })))
            }
            _ => None,
        }
    }

    /// The heap it holds: its box, its maps (`ElemMap::meter`, each at its most) and the cache's
    /// set of uncovered deletes ([`uncovered_set_bytes`]); the carried sets counted apart.
    fn heap(&self) -> u64 {
        std::mem::size_of::<Full>() as u64
            + uncovered_set_bytes(self.ex.uncovered.len())
            + ElemMap::Dels.meter(self.dels.len())
            + ElemMap::Undels.meter(self.undels.len())
            + ElemMap::Drops.meter(self.drops.len())
            + ElemMap::Restores.meter(self.restores.len())
    }

    /// The existence cache built from the maps: a checkpoint's import, once per element, O(its
    /// history); and the tests' recount.
    fn ex_by_scan(&self) -> ExCache {
        let undel = |nonempty: bool| {
            max_by_stamp(
                self.undels
                    .iter()
                    .filter(|(_, (_, c))| !nonempty || !c.is_empty())
                    .map(|(i, (st, _))| (*i, *st)),
            )
        };
        ExCache {
            max_drop: max_by_stamp(self.drops.iter().map(|(i, s)| (*i, *s))),
            max_undel: undel(false),
            max_cov_undel: undel(true),
            uncovered: self
                .dels
                .iter()
                .filter(|(_, (_, c))| !*c)
                .map(|(i, (st, _))| (*st, *i))
                .collect(),
            cover_ids: self.undels.values().map(|(_, c)| c.len() as u64).sum(),
        }
    }
}

/// How existence is read (the planted rules are test-only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum ExRule {
    #[default]
    Correct,
}

fn max_by_stamp(it: impl Iterator<Item = (RawId, Stamp)>) -> Option<(Stamp, RawId)> {
    it.map(|(id, st)| (st, id)).max()
}

impl Elem {
    /// The insert: its stamp and ID.
    fn ins(&self) -> (Stamp, RawId) {
        self.ins.get()
    }

    /// The winning position write (insert or move): its stamp and slot (= its ID).
    fn pos(&self) -> (Stamp, RawId) {
        self.pos.as_deref().unwrap_or(&self.ins).get()
    }

    /// The winning value write: its stamp and ID.
    fn val(&self) -> (Stamp, RawId) {
        self.val.as_deref().unwrap_or(&self.ins).get()
    }

    /// The general form of the history (`None`: it is in a small one).
    fn full(&self) -> Option<&Full> {
        match &self.hist {
            Hist::Many(f) => Some(f),
            _ => None,
        }
    }

    /// The history in its general form, a small one moved into it.
    fn full_mut(&mut self) -> R<&mut Full> {
        if !matches!(self.hist, Hist::Many(_)) {
            let mut f = Box::<Full>::default();
            f.dels = self.dels().map(|(i, s, c)| (i, (s, c))).collect();
            f.undels = self.undels().map(|(i, s, c)| (i, (s, c.into()))).collect();
            f.drops = self.drops().collect();
            f.restores = self.restores().collect();
            f.ex = f.ex_by_scan();
            self.hist = Hist::Many(f);
        }
        match &mut self.hist {
            Hist::Many(f) => Ok(f),
            _ => Err(bug("a row's history")),
        }
    }

    /// The deletes, ascending by ID: each with its stamp and whether an undel covers it.
    fn dels(&self) -> impl Iterator<Item = (RawId, Stamp, bool)> + '_ {
        let one = match &self.hist {
            Hist::Del(d) => Some((d, false)),
            Hist::Dropped(x) => Some((&x.del, false)),
            Hist::Undone(x) => Some((&x.del, true)),
            Hist::None | Hist::Many(_) => None,
        };
        let many = self.full().into_iter().flat_map(|f| f.dels.iter());
        one.into_iter()
            .map(|(d, c)| (d.id, d.stamp(), c))
            .chain(many.map(|(i, (s, c))| (*i, *s, *c)))
    }

    /// The undone delete and its undel, held small.
    fn undone(&self) -> Option<&Undone> {
        match &self.hist {
            Hist::Undone(x) => Some(x),
            _ => None,
        }
    }

    /// The undels, ascending by ID: each with its stamp and carried set.
    fn undels(&self) -> impl Iterator<Item = (RawId, Stamp, &[RawId])> + '_ {
        let one = self
            .undone()
            .map(|x| (x.undel.id, x.undel.stamp(), std::slice::from_ref(&x.del.id)));
        let many = self.full().into_iter().flat_map(|f| f.undels.iter());
        one.into_iter()
            .chain(many.map(|(i, (s, c))| (*i, *s, &c[..])))
    }

    /// The drops, ascending by ID.
    fn drops(&self) -> impl Iterator<Item = (RawId, Stamp)> + '_ {
        let one = match &self.hist {
            Hist::Dropped(x) => Some((x.drop.id, x.drop.stamp())),
            _ => None,
        };
        let many = self.full().into_iter().flat_map(|f| f.drops.iter());
        one.into_iter().chain(many.map(|(i, s)| (*i, *s)))
    }

    /// The restoring writes, ascending by ID: each with the write it restores.
    fn restores(&self) -> impl Iterator<Item = (RawId, RawId)> + '_ {
        let one = self.undone().filter(|x| x.restored != ROOT);
        let many = self.full().into_iter().flat_map(|f| f.restores.iter());
        one.map(|x| (x.undel.id, x.restored))
            .into_iter()
            .chain(many.map(|(w, r)| (*w, *r)))
    }

    /// The write that `w` restores, if it names one.
    fn restored_by(&self, w: RawId) -> Option<RawId> {
        match &self.hist {
            Hist::Many(f) => f.restores.get(&w).copied(),
            _ => self.restores().find(|(x, _)| *x == w).map(|(_, r)| r),
        }
    }

    /// Whether `d` is a delete of this element.
    fn has_delete(&self, d: RawId) -> bool {
        match &self.hist {
            Hist::Many(f) => f.dels.contains_key(&d),
            _ => self.dels().any(|(x, _, _)| x == d),
        }
    }

    /// The history's one delete, if undel set `cover` carries exactly it: its small form stays.
    fn undoes(&self, cover: &[RawId]) -> Option<Write> {
        match self.hist {
            Hist::Del(d) if *cover == [d.id] => Some(d),
            _ => None,
        }
    }

    /// The heap this element holds outside the tree's node: its key's and value's bytes, its
    /// boxed history and the undels' carried sets (the sender pays). The meter's share,
    /// kept by difference on every op, so `ListRoot::heap_bytes` stays O(1).
    fn own_heap(&self) -> u64 {
        // (the carried sets' IDs from the cache: no undel walked)
        bench_count!(ListOwnHeap, 0u64);
        self.heap_with(|f| f.ex.cover_ids)
    }

    /// [`Elem::own_heap`], the carried sets' IDs counted by `covers`.
    fn heap_with(&self, covers: impl Fn(&Full) -> u64) -> u64 {
        let value = if let Value::Str(s) = &self.value {
            s.capacity() as u64
        } else {
            0
        };
        let hist = match &self.hist {
            Hist::None | Hist::Del(_) => 0,
            Hist::Dropped(_) => std::mem::size_of::<Dropped>() as u64,
            Hist::Undone(_) => std::mem::size_of::<Undone>() as u64,
            Hist::Many(f) => covers(f) * std::mem::size_of::<RawId>() as u64 + f.heap(),
        };
        let later = u64::from(self.pos.is_some()) + u64::from(self.val.is_some());
        self.key.as_str().len() as u64 + value + later * std::mem::size_of::<Write>() as u64 + hist
    }

    /// Its position slot if it is placed there: `top` (its key's shown element) and not dropped.
    /// Dropped is `existence`'s first case under every rule (a drop held), read in O(1).
    fn placed_slot_if(&self, top: bool) -> Option<RawId> {
        (top && self.drops().next().is_none()).then_some(self.pos().1)
    }

    /// Existence and its holder (`kessel_crdt_reg::read`), from the existence cache: O(1)
    /// whatever the history. The planted rules (tests) read the sets.
    pub(crate) fn existence(&self, rule: ExRule) -> (Existence, RawId) {
        let ExRule::Correct = rule;
        // (the cache: no history entry walked)
        bench_count!(ListExistence, 0u64);
        let f = match &self.hist {
            Hist::None => return (Existence::Live, self.ins.id),
            Hist::Del(d) => return (Existence::Hidden, d.id),
            Hist::Dropped(x) => return (Existence::Dropped, x.drop.id),
            Hist::Undone(x) => return (Existence::Live, x.undel.id),
            Hist::Many(f) => f,
        };
        let c = &f.ex;
        if let Some((_, d)) = c.max_drop {
            return (Existence::Dropped, d);
        }
        // hidden: a delete no undel carries; its holder the highest such
        if let Some(&(_, d)) = c.uncovered.last() {
            return (Existence::Hidden, d);
        }
        // live: the highest undel covering at least one delete (every delete is covered);
        // with no deletes, the highest undel; else the insert
        let h = if f.dels.is_empty() {
            c.max_undel
        } else {
            c.max_cov_undel
        };
        (Existence::Live, h.map_or(self.ins.id, |x| x.1))
    }

    fn holder(&self, facet: Facet, rule: ExRule) -> RawId {
        match facet {
            Facet::Value => self.val().1,
            Facet::Position => self.pos().1,
            Facet::Existence => self.existence(rule).1,
        }
    }

    pub(crate) fn value(&self) -> &Value {
        &self.value
    }
}

// ---------------------------------------------------------------------------------------
// ops

/// A list op as integrated (wire form, IDs only).
#[derive(Clone, Debug)]
pub(crate) enum LOp {
    Insert {
        key: Key,
        left: Option<RawId>,
        right: Option<RawId>,
        side: KSide,
        value: Value,
    },
    Move {
        elem: RawId,
        left: Option<RawId>,
        right: Option<RawId>,
        side: KSide,
    },
    Set {
        elem: RawId,
        value: Value,
    },
    Delete {
        elem: RawId,
    },
    Undel {
        elem: RawId,
        cover: Box<[RawId]>,
    },
    Drop {
        elem: RawId,
    },
}

impl LOp {
    fn kind(&self) -> ListOpKind {
        match self {
            LOp::Insert { .. } => ListOpKind::Insert,
            LOp::Move { .. } => ListOpKind::Move,
            LOp::Set { .. } => ListOpKind::Set,
            LOp::Delete { .. } => ListOpKind::Delete,
            LOp::Undel { .. } => ListOpKind::Restore,
            LOp::Drop { .. } => ListOpKind::Drop,
        }
    }
}

fn facet_of(k: ListOpKind) -> Facet {
    match k {
        ListOpKind::Insert | ListOpKind::Move => Facet::Position,
        ListOpKind::Set => Facet::Value,
        ListOpKind::Delete | ListOpKind::Restore | ListOpKind::Drop => Facet::Existence,
    }
}

/// The happened-before oracle an integration asks: `hb(a, b)` iff `a` is strictly in `b`'s
/// causal past. Both are held.
pub(crate) fn hb_of(g: &Graph) -> impl Fn(RawId, RawId) -> bool + '_ {
    move |a: RawId, b: RawId| a != b && View::of(g).reaches(a, &[b]).unwrap_or(false)
}

// ---------------------------------------------------------------------------------------
// a list root

/// Whether element `x`'s insert is below `ins`, by stamp and then ID.
fn below(elems: &ChunkMap<RawId, Elem>, x: RawId, ins: (Stamp, RawId)) -> bool {
    elems.get(&x).is_some_and(|e| e.ins() < ins)
}

/// One movable-list root's state.
#[derive(Clone, Debug, Default)]
pub(crate) struct ListRoot {
    pub(crate) slots: Slots,
    elems: ChunkMap<RawId, Elem>,
    /// Key → its elements, by insert stamp ascending (the shown one is the last).
    by_key: KMap<Key, Ids>,
    /// The elements' own heap ([`Elem::own_heap`]) and the key index's vectors, by difference.
    extra_bytes: u64,
    pub(crate) rule: ExRule,
}

impl ListRoot {
    pub(crate) fn elem(&self, e: RawId) -> Option<&Elem> {
        self.elems.get(&e)
    }

    /// Whether `d` is a delete of element `e`.
    pub(crate) fn has_delete(&self, e: RawId, d: RawId) -> bool {
        self.elems.get(&e).is_some_and(|x| x.has_delete(d))
    }

    pub(crate) fn has_elem(&self, e: RawId) -> bool {
        self.elems.contains_key(&e)
    }

    pub(crate) fn has_slot(&self, s: RawId) -> bool {
        self.slots.has(s)
    }

    pub(crate) fn elem_of_slot(&self, s: RawId) -> Option<RawId> {
        self.slots.seq.elem_of(s)
    }

    /// The element a key resolves to: the highest insert of that key.
    pub(crate) fn resolve(&self, key: &Key) -> Option<RawId> {
        phase!(
            StructResolve,
            self.by_key.get(key).and_then(|v| v.last()).copied()
        )
    }

    /// Every element with this key, any state (E860's local check: all held events are in a
    /// local op's past).
    pub(crate) fn key_known(&self, key: &Key) -> bool {
        self.by_key.contains_key(key)
    }

    /// The elements of a key (their insert IDs).
    pub(crate) fn elems_of_key(&self, key: &Key) -> Vec<RawId> {
        self.by_key.get(key).map(|v| v.to_vec()).unwrap_or_default()
    }

    pub(crate) fn drops_of(&self, e: RawId) -> Vec<RawId> {
        self.elems
            .get(&e)
            .map(|x| x.drops().map(|(d, _)| d).collect())
            .unwrap_or_default()
    }

    pub(crate) fn existence_of(&self, e: RawId) -> Option<Existence> {
        self.elems.get(&e).map(|x| x.existence(self.rule).0)
    }

    fn shown_slot(&self, e: &Elem) -> Option<RawId> {
        self.shown_slot_if_top(e, self.is_top(e))
    }

    /// [`ListRoot::shown_slot`] with `top` (whether `e` is its key's shown element) known.
    fn shown_slot_if_top(&self, e: &Elem, top: bool) -> Option<RawId> {
        (top && e.existence(self.rule).0 == Existence::Live).then_some(e.pos().1)
    }

    /// Whether `e` is its key's shown element: the highest insert of the key by
    /// `(lamport, agent)`. The others are
    /// **shadowed**: in no listing, no live index; [`ListRoot::shadowed`] reports them.
    fn is_top(&self, e: &Elem) -> bool {
        self.by_key
            .get(&e.key)
            .and_then(|v| v.last())
            .is_some_and(|x| *x == e.ins.id)
    }

    /// The shadowed elements (a concurrently duplicated key's lower inserts), by key.
    pub(crate) fn shadowed(&self) -> Vec<(Key, RawId)> {
        let mut out = Vec::new();
        for (k, v) in self.by_key.iter() {
            for x in v.iter().rev().skip(1) {
                out.push((k.clone(), *x));
            }
        }
        out
    }

    /// The live index of element `e` (`None`: not shown).
    pub(crate) fn index_of(&self, e: RawId) -> Option<usize> {
        let el = self.elems.get(&e)?;
        self.slots.visible_index(self.shown_slot(el)?)
    }

    /// The live elements, in order.
    pub(crate) fn visible(&self) -> Vec<RawId> {
        self.slots.seq.shown_elems().collect()
    }

    /// Elements in place order (each at its position slot): live and hidden, not dropped.
    pub(crate) fn places(&self) -> Vec<RawId> {
        self.slots
            .seq
            .iter_with_elem()
            .filter_map(|(s, e)| self.placed_as(s, e))
            .collect()
    }

    /// Elements hidden (not dropped), in place order.
    pub(crate) fn hidden(&self) -> Vec<RawId> {
        self.places()
            .into_iter()
            .filter(|e| self.existence_of(*e) == Some(Existence::Hidden))
            .collect()
    }

    pub(crate) fn left_chain(&self, e: RawId) -> LeftChain {
        self.elems
            .get(&e)
            .map_or_else(Vec::new, |el| self.left_chain_of(el))
    }

    /// [`ListRoot::left_chain`] of an element already read: from e's place, the placed slots
    /// before it (each found by a seek on the slot order's placed count, `SlotSeq::prev_placed`,
    /// whatever the slots left behind between them), at most `LEFT_CHAIN_CAP` of them. O(8 log n).
    fn left_chain_of(&self, el: &Elem) -> LeftChain {
        let mut out = Vec::new();
        if el.existence(self.rule).0 == Existence::Dropped {
            return out;
        }
        let mut s = el.pos().1;
        while out.len() < LEFT_CHAIN_CAP {
            let Some(Some((p, pe))) = self.slots.seq.prev_placed(s) else {
                break;
            };
            s = p;
            // (a placed slot's element is held: `placed_elem`'s lookup, kept as the walk's)
            let Some(xel) = self.elems.get(&pe) else {
                continue;
            };
            out.push(xel.key.clone());
            if xel.existence(self.rule).0 == Existence::Live {
                break;
            }
        }
        bench_count!(ListLeftChain, seeked);
        out
    }

    /// The placed slot of an element: its position slot if it is its key's shown element and
    /// not dropped.
    fn placed_slot(&self, e: &Elem) -> Option<RawId> {
        e.placed_slot_if(self.is_top(e))
    }

    /// Re-place `e`'s slots after its key's shown element changed (as [`ListRoot::refresh`] for
    /// the shown bit): its old placed slot off, its new on, nothing written when unchanged.
    fn refresh_placed(&mut self, e: RawId, old_placed: Option<RawId>) {
        let new = self.elems.get(&e).and_then(|el| self.placed_slot(el));
        if new != old_placed {
            if let Some(s) = old_placed {
                self.slots.set_placed(s, false);
            }
            if let Some(s) = new {
                self.slots.set_placed(s, true);
            }
        }
    }

    /// The element placed at slot `s` (its position slot), unless dropped.
    /// (the slot's element read off the slot order's entry)
    fn placed_as(&self, s: RawId, e: RawId) -> Option<RawId> {
        self.placed_elem(s, e).map(|_| e)
    }

    /// [`ListRoot::placed_as`], the element read (one lookup).
    fn placed_elem(&self, s: RawId, e: RawId) -> Option<&Elem> {
        let el = self.elems.get(&e)?;
        if !self.is_top(el) {
            return None;
        }
        (el.pos().1 == s && el.existence(self.rule).0 != Existence::Dropped).then_some(el)
    }

    pub(crate) fn state(&self, key: &Key) -> ElemState {
        let Some(e) = self.resolve(key) else {
            return ElemState::Unknown;
        };
        match self.existence_of(e) {
            Some(Existence::Live) => self.index_of(e).map_or(ElemState::Hidden, ElemState::Live),
            Some(Existence::Hidden) => ElemState::Hidden,
            Some(Existence::Dropped) => ElemState::Dropped,
            None => ElemState::Unknown,
        }
    }

    pub(crate) fn winner(&self, e: RawId, facet: Facet) -> Option<RawId> {
        self.elems.get(&e).map(|x| x.holder(facet, self.rule))
    }

    pub(crate) fn winner_resolved(&self, e: RawId, facet: Facet) -> Option<RawId> {
        let el = self.elems.get(&e)?;
        let w = el.holder(facet, self.rule);
        Some(el.restored_by(w).unwrap_or(w))
    }

    pub(crate) fn deletes_of(&self, e: RawId) -> Vec<RawId> {
        self.elems
            .get(&e)
            .map(|x| x.dels().map(|(d, _, _)| d).collect())
            .unwrap_or_default()
    }

    pub(crate) fn uncovered_deletes_of(&self, e: RawId) -> Vec<RawId> {
        self.elems
            .get(&e)
            .map(|x| {
                x.dels()
                    .filter(|(_, _, c)| !*c)
                    .map(|(d, _, _)| d)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The element's undels held, each with the deletes it carries (sorted): the door reads
    /// which of an author's own deletes an undel in a new op's past already covers.
    pub(crate) fn undel_sets(&self, e: RawId) -> Vec<(RawId, &[RawId])> {
        self.elems
            .get(&e)
            .map(|x| x.undels().map(|(u, _, c)| (u, c)).collect())
            .unwrap_or_default()
    }

    pub(crate) fn covering_undels(&self, e: RawId) -> Vec<RawId> {
        self.elems
            .get(&e)
            .map(|x| {
                x.undels()
                    .filter(|(_, _, c)| !c.is_empty())
                    .map(|(u, _, _)| u)
                    .collect()
            })
            .unwrap_or_default()
    }

    pub(crate) fn elem_count(&self) -> (u64, u64) {
        let mut live = 0;
        let mut hidden = 0;
        for (_, el) in self.elems.iter().filter(|(_, el)| self.is_top(el)) {
            match el.existence(self.rule).0 {
                Existence::Live => live += 1,
                Existence::Hidden => hidden += 1,
                Existence::Dropped => {}
            }
        }
        (live, hidden)
    }

    pub(crate) fn heap_bytes(&self) -> u64 {
        // the trees' exact counters plus what they point at, all O(1) (a release-build row checks
        // them against the allocator)
        (self.elems.heap_bytes() + self.by_key.heap_bytes()) as u64
            + self.slots.heap_bytes()
            + self.extra_bytes
    }

    /// The visible (index, value) of `e` (`None`: not shown).
    fn vis(&self, e: RawId) -> Option<(usize, Value)> {
        span!(StructVis);
        let el = self.elems.get(&e)?;
        let i = self.index_of(e)?;
        Some((i, el.value.clone()))
    }

    /// Re-show `e`'s slots after its registers changed: its old shown slot off, its new on.
    /// Returns the new shown slot. Nothing is written when it didn't change (a set, a
    /// delete of a hidden element): two path writes saved per such op.
    fn refresh(&mut self, e: RawId, old_shown: Option<RawId>) -> Option<RawId> {
        let new = self.elems.get(&e).and_then(|el| self.shown_slot(el));
        if new != old_shown {
            if let Some(s) = old_shown {
                self.slots.set_shown(s, false);
            }
            if let Some(s) = new {
                self.slots.set_shown(s, true);
            }
        }
        new
    }

    /// Integrate one checked op `id` (stamp `st`). Returns the applied-stream entry.
    pub(crate) fn apply(
        &mut self,
        id: RawId,
        st: Stamp,
        op: &LOp,
        restores: Option<RawId>,
        walk: &mut PlaceWalk,
    ) -> R<ListApplied> {
        bench_count!(ListApply, 0u64);
        let kind = op.kind();
        let elem = match op {
            LOp::Insert { .. } => id,
            LOp::Move { elem, .. }
            | LOp::Set { elem, .. }
            | LOp::Delete { elem }
            | LOp::Undel { elem, .. }
            | LOp::Drop { elem } => *elem,
        };
        let before = if kind == ListOpKind::Insert {
            None
        } else {
            Some(
                self.elems
                    .get(&elem)
                    .ok_or(bug("an op on an unknown element"))?,
            )
        };
        let own_before = before.map_or(0, Elem::own_heap);
        let value_before = before.map(|e| e.value.clone());
        let ex_before = before.map(|e| e.existence(self.rule).0);
        let holder_before = before.map(|e| e.holder(facet_of(kind), self.rule));
        // whether the element is its key's shown one: only an insert changes the key map, so for
        // every other op it holds after the op too (one key lookup instead of two)
        let top_before = before.map(|e| self.is_top(e));
        let old_shown = before
            .zip(top_before)
            .and_then(|(e, top)| self.shown_slot_if_top(e, top));
        // its placed slot (the left chain's count), kept as the shown slot is
        let old_placed = before
            .zip(top_before)
            .and_then(|(e, top)| e.placed_slot_if(top));
        // the visible (index, value) before, from what is already read (`vis` would read it
        // all again)
        let vis_before = phase!(
            StructVis,
            old_shown
                .and_then(|s| self.slots.visible_index(s))
                .zip(value_before.clone())
        );
        let left_before = match before {
            Some(el) if kind == ListOpKind::Move => phase!(StructLeftChain, self.left_chain_of(el)),
            _ => Vec::new(),
        };
        // an insert of a key that is already shown: the previous top (if this one outranks it)
        // stops showing, and the stream reports the key's element changing place
        let prev_top = match op {
            LOp::Insert { key, .. } => self
                .resolve(key)
                .filter(|t| self.elems.get(t).is_some_and(|x| x.ins() < (st, id))),
            _ => None,
        };
        let prev_shown = prev_top
            .and_then(|t| self.elems.get(&t))
            .and_then(|x| self.shown_slot(x));
        let prev_placed = prev_top
            .and_then(|t| self.elems.get(&t))
            .and_then(|x| self.placed_slot(x));
        let vis_before = match prev_top {
            Some(t) => self.vis(t),
            None => vis_before,
        };
        match op {
            LOp::Insert {
                key,
                left,
                right,
                side,
                value,
            } => {
                phase!(
                    StructIntegrate,
                    self.slots.integrate(id, id, *left, *right, *side, walk)
                )?;
                self.elems.insert(
                    id,
                    Elem {
                        key: key.clone(),
                        ins: Write::of((st, id)),
                        pos: None,
                        val: None,
                        value: value.clone(),
                        hist: Hist::None,
                    },
                );
                let v = self.by_key.entry_or_insert_with(key, Ids::default);
                let at = v.partition_point(|x| below(&self.elems, *x, (st, id)));
                self.extra_bytes += v.insert(at, id);
            }
            LOp::Move {
                left, right, side, ..
            } => {
                phase!(
                    StructIntegrate,
                    self.slots.integrate(id, elem, *left, *right, *side, walk)
                )?;
                let el = self.elems.get_mut(&elem).ok_or(bug("elem"))?;
                let wins = (st, id) > el.pos();
                if wins {
                    el.pos = Write::later((st, id), el.ins());
                }
            }
            LOp::Set { value, .. } => {
                let el = self.elems.get_mut(&elem).ok_or(bug("elem"))?;
                if (st, id) > el.val() {
                    el.val = Write::later((st, id), el.ins());
                    el.value = value.clone();
                }
            }
            LOp::Delete { .. } => {
                let el = self.elems.get_mut(&elem).ok_or(bug("elem"))?;
                // no undel held carries it: the door refuses an undel carrying a delete this
                // replica doesn't hold, or one outside its past (`check_struct`'s carried-set
                // check, `an_undel_naming_an_unheld_delete_is_refused`), and a checkpoint's import
                // one naming no delete it holds; so it arrives uncovered, no undel walked
                bench_count!(ListDeleteCovered, 0u64);
                if let Hist::None = el.hist {
                    el.hist = Hist::Del(Write::of((st, id)));
                } else {
                    let f = el.full_mut()?;
                    f.ex.uncovered.insert((st, id));
                    f.dels.insert(id, (st, false));
                    // (a drop that came before the one delete: the same small form)
                    if let Some(h) = f.small() {
                        el.hist = h;
                    }
                }
            }
            LOp::Undel { cover, .. }
                if self
                    .elems
                    .get(&elem)
                    .is_some_and(|el| el.undoes(cover).is_some()) =>
            {
                let el = self.elems.get_mut(&elem).ok_or(bug("elem"))?;
                let del = el.undoes(cover).ok_or(bug("a row's one delete"))?;
                el.hist = Hist::Undone(Box::new(Undone {
                    del,
                    undel: Write::of((st, id)),
                    restored: ROOT,
                }));
            }
            LOp::Undel { cover, .. } => {
                let el = self.elems.get_mut(&elem).ok_or(bug("elem"))?;
                let Full {
                    dels,
                    undels,
                    ex: c,
                    ..
                } = el.full_mut()?;
                let miss = false;
                // (every carried ID is a held delete: the door's carried-set check) each covered
                // delete leaves the ordered set, O(log D): the next holder is its maximum
                for d in cover.iter() {
                    if let Some(x) = dels.get_mut(d) {
                        if !x.1 && !miss {
                            c.uncovered.remove(&(x.0, *d));
                        }
                        x.1 = true;
                    }
                }
                // emptied, the set gives back its root node too (std keeps an emptied tree's root
                // allocated; the meter counts an empty set as no bytes, `uncovered_set_bytes(0)`)
                if c.uncovered.is_empty() {
                    c.uncovered = BTreeSet::new();
                }
                c.max_undel = c.max_undel.max(Some((st, id)));
                if !cover.is_empty() {
                    c.max_cov_undel = c.max_cov_undel.max(Some((st, id)));
                }
                c.cover_ids += cover.len() as u64;
                undels.insert(id, (st, cover.clone()));
            }
            LOp::Drop { .. } => {
                let el = self.elems.get_mut(&elem).ok_or(bug("elem"))?;
                if let Hist::Del(del) = el.hist {
                    el.hist = Hist::Dropped(Box::new(Dropped {
                        del,
                        drop: Write::of((st, id)),
                    }));
                } else {
                    let f = el.full_mut()?;
                    f.ex.max_drop = f.ex.max_drop.max(Some((st, id)));
                    f.drops.insert(id, st);
                }
            }
        }
        if let Some(r) = restores {
            if let Some(el) = self.elems.get_mut(&elem) {
                match &mut el.hist {
                    Hist::Undone(x) if x.undel.id == id => x.restored = r,
                    _ => {
                        el.full_mut()?.restores.insert(id, r);
                    }
                }
            }
        }
        let own_after = self.elems.get(&elem).map_or(0, Elem::own_heap);
        self.extra_bytes = (self.extra_bytes + own_after).saturating_sub(own_before);
        // the element after the op, read once: its shown slot, existence, holder, key and value
        let facet = facet_of(kind);
        let (new_shown, new_placed, ex_after, winner, key_after, val_after) = {
            let el = self.elems.get(&elem).ok_or(bug("elem"))?;
            let top = match top_before {
                Some(t) => t,
                None => self.is_top(el),
            };
            (
                self.shown_slot_if_top(el, top),
                el.placed_slot_if(top),
                el.existence(self.rule).0,
                el.holder(facet, self.rule),
                el.key.clone(),
                el.value.clone(),
            )
        };
        // re-show the element's slots (as `refresh`: nothing written when its shown slot didn't
        // change)
        if new_shown != old_shown {
            if let Some(s) = old_shown {
                self.slots.set_shown(s, false);
            }
            if let Some(s) = new_shown {
                self.slots.set_shown(s, true);
            }
        }
        // and its placed slot (an insert, a winning move, a drop)
        if new_placed != old_placed {
            if let Some(s) = old_placed {
                self.slots.set_placed(s, false);
            }
            if let Some(s) = new_placed {
                self.slots.set_placed(s, true);
            }
        }
        if let Some(t) = prev_top {
            self.refresh(t, prev_shown);
            self.refresh_placed(t, prev_placed);
        }
        let vis_after = phase!(
            StructVis,
            new_shown
                .and_then(|s| self.slots.visible_index(s))
                .map(|i| (i, val_after.clone()))
        );
        let effect = if vis_before != vis_after {
            Effect::Visible
        } else if winner == id && ex_after != Existence::Live && kind != ListOpKind::Delete {
            Effect::Hidden
        } else {
            Effect::None {
                winner: eid(winner)?,
            }
        };
        Ok(ListApplied {
            kind,
            key: key_after,
            elem: eid(elem)?,
            write: eid(id)?,
            index_before: vis_before.map(|x| x.0),
            index_after: vis_after.map(|x| x.0),
            value_before,
            value_after: Some(val_after),
            existence_before: ex_before,
            existence_after: ex_after,
            effect,
            left_before,
            restores_write: restores.map(eid).transpose()?,
            holder_before: holder_before.map(eid).transpose()?,
        })
    }
}

// ---------------------------------------------------------------------------------------
// a map root

#[derive(Clone, Debug)]
pub(crate) struct KeyW {
    st: Stamp,
    id: RawId,
    /// `None`: a delete, or a nested root (`root`).
    value: Option<Value>,
    /// The write made a nested root, whose ID is `id`.
    root: bool,
    restores: Option<RawId>,
}

/// A key past the tree's inline bytes lives in an `Arc<[u8]>`: its two counts and its bytes, the
/// allocation padded to the counts' alignment, 8 (`long_key_map_meter_never_under_counts_padding`).
fn long_key_heap(key: &str) -> u64 {
    if key.len() > crate::kmap::INLINE {
        (16 + key.len()).next_multiple_of(8) as u64
    } else {
        0
    }
}

impl KeyW {
    fn value_heap(&self) -> u64 {
        if let Some(Value::Str(s)) = &self.value {
            s.capacity() as u64
        } else {
            0
        }
    }

    fn live(&self) -> bool {
        self.value.is_some() || self.root
    }
}

/// A nested root: a map of plain values, named by the write that made it, at its
/// parent key. It keeps its edits whether or not it is still the root at that key: an edit
/// concurrent with the root's replacement stays with it and isn't shown.
#[derive(Clone, Debug)]
pub(crate) struct Nested {
    key: String,
    map: MapRoot,
}

/// One map root's state.
#[derive(Clone, Debug, Default)]
pub(crate) struct MapRoot {
    keys: KMap<String, KeyW>,
    /// The keys' values' and long keys' heap, by difference (`MapRoot::heap_bytes`).
    extra_bytes: u64,
    /// its nested roots, by the ID of the write that made each
    nested: ChunkMap<RawId, Nested>,
}

impl MapRoot {
    /// A key's plain value (`None`: absent, deleted, or a nested root: see [`MapRoot::root_at`]).
    pub(crate) fn get(&self, key: &str) -> Option<&Value> {
        self.keys.get(key).and_then(|w: &KeyW| w.value.as_ref())
    }

    /// Whether the key is live (a value or a nested root).
    pub(crate) fn live(&self, key: &str) -> bool {
        self.keys.get(key).is_some_and(KeyW::live)
    }

    /// The live nested root at `key`.
    pub(crate) fn root_at(&self, key: &str) -> Option<RawId> {
        self.keys.get(key).filter(|w| w.root).map(|w| w.id)
    }

    /// Whether `id` names a nested root of this map.
    pub(crate) fn has_nested(&self, id: RawId) -> bool {
        self.nested.contains_key(&id)
    }

    /// A nested root's map, by its ID.
    pub(crate) fn nested_map(&self, id: RawId) -> Option<&MapRoot> {
        self.nested.get(&id).map(|n| &n.map)
    }

    /// The plain entries (nested-root keys are listed by [`MapRoot::roots`]).
    pub(crate) fn entries(&self) -> Vec<(String, Value)> {
        self.keys
            .iter()
            .filter_map(|(k, w)| w.value.clone().map(|v| (k.clone(), v)))
            .collect()
    }

    /// The keys holding a live nested root, with its ID.
    pub(crate) fn roots(&self) -> Vec<(String, RawId)> {
        self.keys
            .iter()
            .filter(|(_, w)| w.root)
            .map(|(k, w)| (k.clone(), w.id))
            .collect()
    }

    pub(crate) fn winner(&self, key: &str) -> Option<RawId> {
        self.keys.get(key).map(|w| w.id)
    }

    pub(crate) fn winner_resolved(&self, key: &str) -> Option<RawId> {
        self.keys.get(key).map(|w| w.restores.unwrap_or(w.id))
    }

    pub(crate) fn len(&self) -> (u64, u64) {
        let live = self.keys.values().filter(|w| w.live()).count() as u64;
        (live, self.keys.len() as u64 - live)
    }

    pub(crate) fn heap_bytes(&self) -> u64 {
        // the tree's exact counter plus what it points at (a release-build row checks it against
        // the allocator)
        let nested: u64 = self
            .nested
            .iter()
            .map(|(_, n)| n.key.capacity() as u64 + n.map.heap_bytes())
            .sum();
        self.keys.heap_bytes() as u64 + self.extra_bytes + self.nested.heap_bytes() as u64 + nested
    }

    /// Put a key's write, keeping [`MapRoot::extra_bytes`].
    pub(crate) fn put(&mut self, key: &str, w: KeyW) {
        let added = w.value_heap()
            + if self.keys.contains_key(key) {
                0
            } else {
                long_key_heap(key)
            };
        let gone = self.keys.get(key).map_or(0, KeyW::value_heap);
        self.keys.insert(key, w);
        self.extra_bytes = (self.extra_bytes + added).saturating_sub(gone);
    }

    fn wins(&self, st: Stamp, id: RawId, old: &KeyW) -> bool {
        (st, id) > (old.st, old.id)
    }

    /// Integrate one map write: a set, a delete, or (`root`) a new nested root.
    pub(crate) fn apply(
        &mut self,
        id: RawId,
        st: Stamp,
        key: &str,
        value: Option<Value>,
        restores: Option<RawId>,
    ) -> R<MapApplied> {
        self.write(id, st, key, value, false, restores)
    }

    /// A new nested root at `key`: an LWW write of the key like a set; the root
    /// exists (and keeps its edits) whether or not it wins.
    pub(crate) fn apply_root(
        &mut self,
        id: RawId,
        st: Stamp,
        key: &str,
        restores: Option<RawId>,
    ) -> R<MapApplied> {
        let nested = Nested {
            key: key.to_owned(),
            map: MapRoot::default(),
        };
        self.nested.insert(id, nested);
        self.write(id, st, key, None, true, restores)
    }

    /// A set or delete of `key` inside nested root `target` (the root its writer saw at its
    /// key).
    pub(crate) fn apply_nested(
        &mut self,
        id: RawId,
        st: Stamp,
        target: RawId,
        key: &str,
        value: Option<Value>,
        restores: Option<RawId>,
    ) -> R<MapApplied> {
        let pkey = self
            .nested
            .get(&target)
            .map(|n| n.key.clone())
            .ok_or(bug("an edit into an unknown nested root"))?;
        let replaced = self.root_at(&pkey) != Some(target);
        let n = self.nested.get_mut(&target).ok_or(bug("nested root"))?;
        let mut a = n.map.write(id, st, key, value, false, restores)?;
        a.nested = Some(eid(target)?);
        a.into_replaced_root = replaced;
        if replaced && a.effect == Effect::Visible {
            a.effect = if n.map.winner(key) == Some(id) {
                Effect::Hidden
            } else {
                Effect::None {
                    winner: eid(n.map.winner(key).ok_or(bug("winner"))?)?,
                }
            };
        }
        Ok(a)
    }

    fn write(
        &mut self,
        id: RawId,
        st: Stamp,
        key: &str,
        value: Option<Value>,
        root: bool,
        restores: Option<RawId>,
    ) -> R<MapApplied> {
        let before = self.get(key).cloned();
        let holder_before = self.winner(key);
        let live_before = self.live(key);
        let set = value.is_some();
        let new = KeyW {
            st,
            id,
            value,
            root,
            restores,
        };
        let beats = self.keys.get(key).is_none_or(|old| self.wins(st, id, old));
        if beats {
            self.put(key, new);
        }
        let after = self.get(key).cloned();
        let winner = self.winner(key).ok_or(bug("a written key has a winner"))?;
        let shown_before = holder_before.filter(|_| live_before);
        let shown_after = self.live(key).then_some(winner);
        let effect = if shown_before != shown_after {
            Effect::Visible
        } else if winner == id && !self.live(key) && (set || root) {
            Effect::Hidden
        } else {
            Effect::None {
                winner: eid(winner)?,
            }
        };
        Ok(MapApplied {
            set,
            key: key.to_owned(),
            write: eid(id)?,
            before,
            after,
            effect,
            restores_write: restores.map(eid).transpose()?,
            holder_before: holder_before.map(eid).transpose()?,
            new_root: root,
            nested: None,
            into_replaced_root: false,
        })
    }
}

// ---------------------------------------------------------------------------------------
// a document's structured roots

/// One structured root.
#[derive(Clone, Debug)]
pub(crate) enum SRoot {
    List(Arc<ListRoot>),
    Map(Arc<MapRoot>),
}

/// A document's structured roots, by root index (the codec's root-table order). Each root is
/// behind an `Arc`, so a clone (a snapshot, an edit's rollback point) is O(roots) and the
/// first write after it copies that root.
#[derive(Clone, Debug, Default)]
pub(crate) struct Structs {
    pub(crate) roots: BTreeMap<usize, SRoot>,
}

/// The ops a change applied to one structured root, in apply order.
#[derive(Clone, Debug)]
pub(crate) enum Ops {
    List(Vec<ListApplied>),
    Map(Vec<MapApplied>),
}

impl Structs {
    pub(crate) fn new(kinds: &[RootKind]) -> Structs {
        let mut roots = BTreeMap::new();
        for (i, k) in kinds.iter().enumerate() {
            match k {
                RootKind::MovableList => {
                    roots.insert(i, SRoot::List(Arc::new(ListRoot::default())));
                }
                RootKind::Map => {
                    roots.insert(i, SRoot::Map(Arc::new(MapRoot::default())));
                }
                _ => {}
            }
        }
        Structs { roots }
    }

    /// The Swap: `self`, the structured roots of the loaded new
    /// generation, about to replace `live`'s; each root's live-only fields are taken from `live`'s
    /// root of the same index. Every field is classified by an exhaustive destructure:
    /// - a list root: `slots`, `elems`, `by_key`, `extra_bytes` are its state (the compacted
    ///   state's own); carried: `rule` (how existence is read; the planted rules are test-only),
    ///   tests only `show_shadowed`;
    /// - a map root: `keys`, `extra_bytes`, `nested` are its state; carried, tests only:
    ///   `no_agent_tiebreak`, `delete_no_tombstone`, `nested_follows_key`;
    /// - a tree root: all its state (its `conc` flag is the load's, as a reload's).
    ///
    /// O(roots): a root is copied only where a carried field differs.
    pub(crate) fn carry_live(&mut self, live: &Structs) {
        for (i, root) in self.roots.iter_mut() {
            match (root, live.roots.get(i)) {
                (SRoot::List(new), Some(SRoot::List(old))) => {
                    let ListRoot {
                        slots: _,
                        elems: _,
                        by_key: _,
                        extra_bytes: _,
                        rule,
                    } = &**old;
                    if new.rule != *rule {
                        Arc::make_mut(new).rule = *rule;
                    }
                }
                // outside tests a map root carries nothing: the destructure still classifies it
                (SRoot::Map(_), Some(SRoot::Map(old))) => {
                    let MapRoot {
                        keys: _,
                        extra_bytes: _,
                        nested: _,
                    } = &**old;
                }
                _ => {}
            }
        }
    }

    pub(crate) fn list(&self, i: usize) -> Option<&ListRoot> {
        match self.roots.get(&i) {
            Some(SRoot::List(l)) => Some(l),
            _ => None,
        }
    }

    pub(crate) fn map(&self, i: usize) -> Option<&MapRoot> {
        match self.roots.get(&i) {
            Some(SRoot::Map(m)) => Some(m),
            _ => None,
        }
    }

    pub(crate) fn list_mut(&mut self, i: usize) -> Option<&mut ListRoot> {
        match self.roots.get_mut(&i) {
            Some(SRoot::List(l)) => {
                // the copy on write of a shared root (the first write after a clone)
                if Arc::strong_count(l) > 1 {
                    Some(phase!(StructCowList, Arc::make_mut(l)))
                } else {
                    Some(Arc::make_mut(l))
                }
            }
            _ => None,
        }
    }

    pub(crate) fn map_mut(&mut self, i: usize) -> Option<&mut MapRoot> {
        match self.roots.get_mut(&i) {
            Some(SRoot::Map(m)) => {
                if Arc::strong_count(m) > 1 {
                    Some(phase!(StructCowMap, Arc::make_mut(m)))
                } else {
                    Some(Arc::make_mut(m))
                }
            }
            _ => None,
        }
    }

    /// Whether every structured root is empty (the checkpoint record has no structured part in this
    /// release).
    pub(crate) fn is_empty(&self) -> bool {
        self.roots.values().all(|r| match r {
            SRoot::List(l) => l.elems.len() == 0,
            SRoot::Map(m) => m.keys.is_empty() && m.nested.len() == 0,
        })
    }

    /// The roots' heap: what each holds, each root's own `Arc` (two counts and the root), and the
    /// map of the roots (a std B-tree, at its most: `meter::bt_most`).
    pub(crate) fn heap_bytes(&self) -> u64 {
        let arc = |root: usize| (16 + root) as u64;
        let map = crate::meter::bt_most(
            self.roots.len(),
            std::mem::size_of::<usize>() + std::mem::size_of::<SRoot>(),
        );
        map + self
            .roots
            .values()
            .map(|r| match r {
                SRoot::List(l) => arc(std::mem::size_of::<ListRoot>()) + l.heap_bytes(),
                SRoot::Map(m) => arc(std::mem::size_of::<MapRoot>()) + m.heap_bytes(),
            })
            .sum::<u64>()
    }

    /// (live, hidden) elements and map keys (`Meter::live_elems`, `hidden_elems`).
    pub(crate) fn counts(&self) -> (u64, u64) {
        let mut out = (0, 0);
        for r in self.roots.values() {
            let (a, b) = match r {
                SRoot::List(l) => l.elem_count(),
                SRoot::Map(m) => m.len(),
            };
            out.0 += a;
            out.1 += b;
        }
        out
    }
}

/// A list key: 1..=24 bytes of `[0-9a-z._-]`.
pub(crate) fn list_key_ok(k: &str) -> bool {
    !k.is_empty()
        && k.len() <= crate::structured::MAX_KEY_LEN
        && k.bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'z' | b'.' | b'_' | b'-'))
}

pub(crate) fn map_key_ok(k: &str) -> bool {
    k.len() <= crate::structured::MAX_MAP_KEY_LEN && !k.contains('\0')
}

/// An op refusal on a structured root.
pub(crate) fn op_refusal(root: &str, index: usize, code: Code) -> Refusal {
    Refusal::Op {
        root: root.to_owned(),
        index,
        code,
        spent: crate::refusal::WorkSpent::ZERO,
    }
}

#[cfg(fuzzing)]
impl ListRoot {
    /// The path digest's list section: the label-free slot order (tombstones included), the
    /// FugueMax tree per slot (right origin, left and right children in sibling order: the state
    /// a future placement reads), every element's registers and existence ops, and the key
    /// index. Each as `(part, text)`.
    #[cfg(fuzzing)]
    pub(crate) fn observe(&self) -> [(&'static str, String); 4] {
        let [order, tree, elems, keys, _, _] = self.observe_parts();
        [order, tree, elems, keys]
    }

    /// [`ListRoot::observe`]'s parts, and the replica digest's split of the registers
    /// (`engine_replica.rs`): `registers`, every element's registers without its restored writes,
    /// and `restores`, those writes (local provenance: `restores_write` never reaches the wire).
    pub(crate) fn observe_parts(&self) -> [(&'static str, String); 6] {
        classified!(
            self,
            ListRoot {
                read: [slots, elems, by_key],
                excluded: [extra_bytes, rule,]
            }
        );
        classified!(
            &self.slots,
            Slots {
                read: [nodes, seq],
                excluded: [child_bytes, plain_fugue,]
            }
        );
        let (mut order, mut tree, mut elems, mut keys) =
            (String::new(), String::new(), String::new(), String::new());
        let node = |s: RawId, out: &mut String| {
            if let Some(n) = self.slots.nodes.get(&s) {
                classified!(
                    n,
                    Node {
                        read: [ro, kids],
                        excluded: []
                    }
                );
                *out += &format!(
                    "{s:?} ro {:?} left {:?} right {:?}\n",
                    n.ro(),
                    n.left(),
                    n.right()
                );
            } else {
                *out += &format!("{s:?} no node\n");
            }
        };
        node(ROOT, &mut tree);
        for (s, e, shown) in self.slots.seq.observe() {
            order += &format!("{s:?} {e:?} {shown}\n");
            node(s, &mut tree);
        }
        tree += &format!("nodes {}\n", self.slots.nodes.len());
        let (mut bare, mut restores) = (String::new(), String::new());
        for (id, e) in self.elems.iter() {
            classified!(
                e,
                Elem {
                    read: [key, ins, pos, val, value, hist],
                    excluded: []
                }
            );
            if let Some(f) = e.full() {
                classified!(
                    f,
                    Full {
                        read: [dels, undels, drops, restores],
                        excluded: [ex]
                    }
                );
            }
            let dels: BTreeMap<_, _> = e.dels().map(|(i, s, c)| (i, (s, c))).collect();
            let undels: BTreeMap<_, _> = e.undels().map(|(i, s, c)| (i, (s, c))).collect();
            let drops: BTreeMap<_, _> = e.drops().collect();
            let rest: BTreeMap<_, _> = e.restores().collect();
            let regs = format!(
                "{id:?} key {:?} ins {:?} pos {:?} val {:?} dels {dels:?} undels {undels:?} drops {drops:?}",
                e.key, e.ins(), e.pos(), (e.val().0, e.val().1, &e.value)
            );
            elems += &format!("{regs} restores {rest:?}\n");
            bare += &format!("{regs}\n");
            if !rest.is_empty() {
                restores += &format!("{id:?} {rest:?}\n");
            }
        }
        for (k, v) in self.by_key.iter() {
            keys += &format!("{k:?} {v:?}\n");
        }
        [
            ("order", order),
            ("tree", tree),
            ("elems", elems),
            ("keys", keys),
            ("registers", bare),
            ("restores", restores),
        ]
    }
}

#[cfg(fuzzing)]
impl MapRoot {
    #[cfg(fuzzing)]
    pub(crate) fn observe(&self, out: &mut String, at: &str) {
        classified!(
            self,
            MapRoot {
                read: [keys, nested],
                excluded: [extra_bytes,]
            }
        );
        for (k, w) in self.keys.iter() {
            classified!(
                w,
                KeyW {
                    read: [st, id, value, root, restores],
                    excluded: []
                }
            );
            *out += &format!(
                "{at}{k:?} st {:?} id {:?} value {:?} root {} restores {:?}\n",
                w.st, w.id, w.value, w.root, w.restores
            );
        }
        for (id, n) in self.nested.iter() {
            classified!(
                n,
                Nested {
                    read: [key, map],
                    excluded: []
                }
            );
            *out += &format!("{at}nested {id:?} at {:?}\n", n.key);
            n.map.observe(out, &format!("{at}  "));
        }
    }

    /// The replica digest's split of [`MapRoot::observe`] (`engine_replica.rs`): into `writes`
    /// every key's winning write and every nested root as there, without the restored write;
    /// into `restores` each key's restored write (local provenance, never on the wire).
    #[cfg(all(fuzzing, feature = "unstable-multi-writer"))]
    pub(crate) fn observe_split(&self, writes: &mut String, restores: &mut String, at: &str) {
        for (k, w) in self.keys.iter() {
            *writes += &format!(
                "{at}{k:?} st {:?} id {:?} value {:?} root {}\n",
                w.st, w.id, w.value, w.root
            );
            if let Some(r) = w.restores {
                *restores += &format!("{at}{k:?} {r:?}\n");
            }
        }
        for (id, n) in self.nested.iter() {
            *writes += &format!("{at}nested {id:?} at {:?}\n", n.key);
            n.map.observe_split(writes, restores, &format!("{at}  "));
        }
    }
}

impl Slots {
    /// The label-free slot order (tombstones included) and the FugueMax tree per slot (right
    /// origin, left and right children in sibling order), then the node count.
    pub(crate) fn digest_into(
        &self,
        f: &mut crate::engine::cut_digest::Feed,
    ) -> Result<(), crate::refusal::Refusal> {
        // the guard written out (`digest_fields!`'s form, lib.rs): read are `nodes` and `seq`;
        // every other field is set aside by name
        let Slots {
            nodes: _,
            seq: _,
            child_bytes: _,
            plain_fugue: _,
        } = self;
        let node = |s: RawId, f: &mut crate::engine::cut_digest::Feed| match self.nodes.get(&s) {
            Some(n) => {
                digest_fields!(
                    n,
                    Node {
                        read: [ro, kids],
                        excluded: []
                    }
                );
                f.u8(1);
                f.put(&n.ro());
                f.put(n.left());
                f.put(n.right());
            }
            None => f.u8(0),
        };
        f.tag(b"slots");
        node(ROOT, f);
        self.seq.for_each_slot(|s, e, shown| {
            f.item()?;
            f.put(&s);
            f.put(&e);
            f.put(&shown);
            node(s, f);
            Ok(())
        })?;
        f.end();
        f.u64(self.nodes.len() as u64);
        Ok(())
    }
}

impl ListRoot {
    /// the slots, every element's registers and existence ops, and the key index.
    pub(crate) fn digest_into(
        &self,
        f: &mut crate::engine::cut_digest::Feed,
    ) -> Result<(), crate::refusal::Refusal> {
        // the guard written out (`digest_fields!`'s form, lib.rs): read are `slots`, `elems` and
        // `by_key`; every other field is set aside by name
        let ListRoot {
            slots: _,
            elems: _,
            by_key: _,
            extra_bytes: _,
            rule: _,
        } = self;
        self.slots.digest_into(f)?;
        f.tag(b"list elems");
        for (id, e) in self.elems.iter() {
            // the guard written out (`digest_fields!`'s form, lib.rs): read are `key`, `ins`,
            // `pos`, `val`, `value` and `hist`; `inc` is set aside by name
            let Elem {
                key: _,
                ins: _,
                pos: _,
                val: _,
                value: _,
                hist: _,
            } = e;
            if let Some(full) = e.full() {
                digest_fields!(
                    full,
                    Full {
                        read: [dels, undels, drops, restores],
                        excluded: [ex]
                    }
                );
            }
            f.item()?;
            f.put(&id);
            f.put(&e.key);
            f.put(&e.ins());
            f.put(&e.pos());
            f.put(&e.val());
            f.put(&e.value);
            for d in e.dels() {
                f.item()?;
                f.put(&d);
            }
            f.end();
            for (u, st, covers) in e.undels() {
                f.item()?;
                f.put(&u);
                f.put(&st);
                f.put(covers);
            }
            f.end();
            for d in e.drops() {
                f.item()?;
                f.put(&d);
            }
            f.end();
            for r in e.restores() {
                f.item()?;
                f.put(&r);
            }
            f.end();
        }
        f.end();
        f.tag(b"list keys");
        for (k, v) in self.by_key.iter() {
            f.item()?;
            f.put(&k);
            let ids: &[RawId] = match v {
                Ids::None => &[],
                Ids::One(x) => std::slice::from_ref(x),
                Ids::Many(xs) => xs,
            };
            f.put(ids);
        }
        f.end();
        Ok(())
    }
}

impl MapRoot {
    /// per key its winning write (stamp, ID, value, nested-root flag, restored write), and
    /// every nested root by its making write, replaced ones included, with its own keys.
    pub(crate) fn digest_into(
        &self,
        f: &mut crate::engine::cut_digest::Feed,
    ) -> Result<(), crate::refusal::Refusal> {
        // the guard written out (`digest_fields!`'s form, lib.rs): read are `keys` and `nested`;
        // every other field is set aside by name
        let MapRoot {
            keys: _,
            nested: _,
            extra_bytes: _,
        } = self;
        f.tag(b"map keys");
        for (k, w) in self.keys.iter() {
            digest_fields!(
                w,
                KeyW {
                    read: [st, id, value, root, restores],
                    excluded: []
                }
            );
            f.item()?;
            f.put(&k);
            f.put(&w.st);
            f.put(&w.id);
            f.put(&w.value);
            f.put(&w.root);
            f.put(&w.restores);
        }
        f.end();
        f.tag(b"map nested");
        for (id, n) in self.nested.iter() {
            // the guard written out (`digest_fields!`'s form, lib.rs): read are `key` and `map`;
            // `edits` is set aside by name
            let Nested { key: _, map: _ } = n;
            f.item()?;
            f.put(&id);
            f.put(n.key.as_str());
            n.map.digest_into(f)?;
        }
        f.end();
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// the replica digest's test-only bugs (test builds: `engine_replica.rs`)

/// The codes, re-exported for the engine's checks.
pub(crate) mod code {
    pub(crate) use super::codes::{
        ANCHOR_DROPPED, ANCHOR_DROPPED_CONCURRENTLY, BAD_KEY, DROP_LIVE, KEY_REUSED,
        KEY_REUSED_CONCURRENTLY, RESTORE_COVER_MISMATCH, SELF_ANCHOR, TARGET_DROPPED,
        UNDEL_COVER_TOO_LARGE, UNKNOWN_KEY,
    };
}
