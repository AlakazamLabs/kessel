//! a list or map root to and from its checkpoint section (`crate::codec::ckpt`).
//!
//! **Export.** Only state is written: the slot order as maximal runs in list order (the tree's
//! placements), every element's key, insert key, moves, winning position and value writes,
//! existence ops with their flags, restores and value; every map key's winning write and every
//! nested root. Labels, shown bits, `by_key` and the tour's open and close tokens are derived,
//! never stored.
//!
//! **Import** checks before it trusts:
//! - every slot, element and write is an event of the graph; a stored register key is never
//!   above its event's lamport (`lamport − lww_delta`, U5) and a stored existence lamport is
//!   the event's; the winning position is one of the element's slots and outranks the insert;
//! - every slot is exactly one element's insert or one of its moves, once;
//! - placement: a parent and a right origin are slots of the root with lower lamports (so the
//!   tree is acyclic and causal), a left child's parent is its right origin;
//! - **the order, in O(n):** the children of each node in list order must be FugueMax's
//!   sibling order (left children by ID; right children by their right origins' positions,
//!   later first, then by ID: `Slots::integrate`'s Def. 6 rule), and the list must be the
//!   tree's in-order walk;
//! - the `covered` and `covers` flags are what integration computes from the graph.
//!
//! Then the slot order is built directly: the verified tree's Euler tour in O(n) (labels spread
//! evenly, `slotseq::TourBuilder`). The caller re-encodes what it built and compares.
//! [`ListRoot::import_reintegrated`] is the test oracle: it re-integrates every slot in a
//! causal order instead of verifying.

use super::*;
use crate::codec::engine_internal::ckpt::{
    DropWrite, ExistenceWrite, ListElem, ListSection, LwwWrite, MapKeyKind, MapKeyWrite,
    MapSection, NestedMap, RestoreEntry, SlotRun,
};
use crate::codec::{ContentValue, Placement, RightOrigin, Side as CSide};
use crate::slotseq::{Tok, TourBuilder};

fn bad() -> Refusal {
    Refusal::LoadCheck {
        record: crate::codec::format::RecordIndex(1),
    }
}

fn ok(c: bool) -> R<()> {
    if c {
        Ok(())
    } else {
        Err(bad())
    }
}

fn raw(e: EventId) -> RawId {
    crate::bridge::raw(e)
}

pub(crate) fn to_value(v: &ContentValue) -> Value {
    match v {
        ContentValue::Null => Value::Null,
        ContentValue::Str(s) => Value::Str(s.clone()),
        // the codec's guard (`new_variants_change_the_core_too`) breaks before this can be reached
        #[allow(unreachable_patterns)]
        _ => {
            debug_assert!(false, "a content value this engine doesn't know");
            Value::Null
        }
    }
}

fn to_content(v: &Value) -> ContentValue {
    match v {
        Value::Str(s) => ContentValue::Str(s.clone()),
        _ => ContentValue::Null,
    }
}

fn planted(_m: ()) -> bool {
    false
}

// outside test builds, nothing is planted
macro_rules! planted_ck {
    ($m:ident) => {{
        let p = planted(());
        p
    }};
}

/// One slot of a list in list order: its placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotAt {
    id: RawId,
    parent: RawId,
    side: KSide,
    ro: Option<RawId>,
}

/// The slots of a walk as maximal runs (list order): a slot that is the implicit right child of
/// the one before, with the same right origin, extends its run.
fn runs_of(walk: &[SlotAt]) -> R<Vec<SlotRun>> {
    let mut runs: Vec<SlotRun> = Vec::new();
    let mut prev: Option<RawId> = None;
    for s in walk {
        let implicit = s.side == KSide::Right
            && s.id.seq > 0
            && s.parent == RawId::new(s.id.agent, s.id.seq - 1);
        let right = match s.ro {
            Some(r) => RightOrigin::Elem(eid(r)?),
            None => RightOrigin::End,
        };
        if let (true, Some(p), Some(last)) = (implicit, prev, runs.last_mut()) {
            if p == s.parent
                && last.right == right
                && last.start.agent.get() == s.id.agent
                && last.start.seq.get() + last.len == s.id.seq
            {
                last.len += 1;
                prev = Some(s.id);
                continue;
            }
        }
        let place = if implicit {
            None
        } else {
            Some(Placement {
                parent: if s.parent == ROOT {
                    None
                } else {
                    Some(eid(s.parent)?)
                },
                side: if s.side == KSide::Left {
                    CSide::Left
                } else {
                    CSide::Right
                },
            })
        };
        runs.push(SlotRun::new(eid(s.id)?, 1, place, right));
        prev = Some(s.id);
    }
    Ok(runs)
}

impl Slots {
    /// Every slot in list order with its parent, side and right origin: the in-order walk of
    /// the tree (iterative).
    fn walk(&self) -> R<Vec<SlotAt>> {
        enum V {
            Enter(RawId, RawId, KSide),
            Emit(RawId, RawId, KSide),
        }
        let mut out = Vec::with_capacity(self.seq.len());
        let mut stack = vec![V::Enter(ROOT, ROOT, KSide::Right)];
        while let Some(v) = stack.pop() {
            match v {
                V::Emit(x, p, side) => {
                    let ro = self.nodes.get(&x).ok_or(bug("a slot's node"))?.ro;
                    out.push(SlotAt {
                        id: x,
                        parent: p,
                        side,
                        ro,
                    });
                }
                V::Enter(x, p, side) => {
                    let n = self.nodes.get(&x).ok_or(bug("a slot's node"))?;
                    for &c in n.right.iter().rev() {
                        stack.push(V::Enter(c, x, KSide::Right));
                    }
                    if x != ROOT {
                        stack.push(V::Emit(x, p, side));
                    }
                    for &c in n.left.iter().rev() {
                        stack.push(V::Enter(c, x, KSide::Left));
                    }
                }
            }
        }
        if out.len() != self.seq.len() {
            return Err(bug("the tree's walk is the slot order"));
        }
        Ok(out)
    }
}

fn dels_of(m: &BTreeMap<RawId, (Stamp, bool)>) -> R<Vec<ExistenceWrite>> {
    m.iter()
        .map(|(id, (st, _))| Ok(ExistenceWrite::delete(eid(*id)?, st.0)))
        .collect()
}

fn undels_of(m: &BTreeMap<RawId, (Stamp, Box<[RawId]>)>) -> R<Vec<ExistenceWrite>> {
    m.iter()
        .map(|(id, (st, c))| {
            Ok(ExistenceWrite::undel(
                eid(*id)?,
                st.0,
                c.iter().map(|d| eid(*d)).collect::<R<Vec<_>>>()?,
            ))
        })
        .collect()
}

impl ListRoot {
    /// This root as its checkpoint section.
    pub(crate) fn export(&self) -> R<ListSection> {
        let runs = runs_of(&self.slots.walk()?)?;
        let mut moves: BTreeMap<RawId, Vec<RawId>> = BTreeMap::new();
        for (s, e) in self.slots.seq.iter_with_elem() {
            if s != e {
                moves.entry(e).or_default().push(s);
            }
        }
        let mut elems = Vec::with_capacity(self.elems.len());
        for (id, el) in self.elems.iter() {
            let mut mv = moves.remove(id).unwrap_or_default();
            mv.sort();
            let write = |w: (Stamp, RawId)| -> R<Option<LwwWrite>> {
                if w.1 == *id {
                    Ok(None)
                } else {
                    Ok(Some(LwwWrite::new(eid(w.1)?, w.0 .0)))
                }
            };
            let mut x = ListElem::new(
                eid(*id)?,
                el.key.as_str().to_owned(),
                el.ins.0 .0,
                to_content(&el.val.2),
            );
            x.moves = mv.into_iter().map(eid).collect::<R<Vec<_>>>()?;
            x.pos = write(el.pos)?;
            x.val = write((el.val.0, el.val.1))?;
            x.dels = dels_of(&el.dels)?;
            x.undels = undels_of(&el.undels)?;
            x.drops = el
                .drops
                .iter()
                .map(|(d, st)| Ok(DropWrite::new(eid(*d)?, st.0)))
                .collect::<R<Vec<_>>>()?;
            x.restores = el
                .restores
                .iter()
                .map(|(w, r)| Ok(RestoreEntry::new(eid(*w)?, eid(*r)?)))
                .collect::<R<Vec<_>>>()?;
            elems.push(x);
        }
        Ok(ListSection::new(runs, elems))
    }

    /// The root a checkpoint section describes, checked and its order verified in O(n) (module
    /// docs).
    pub(crate) fn import(sec: &ListSection, g: &Graph) -> R<ListRoot> {
        Self::import_with(sec, g, false)
    }

    fn import_with(sec: &ListSection, g: &Graph, reintegrate: bool) -> R<ListRoot> {
        // the event's lamport, `None` below the
        // compacted prefix's kept changes, where the graph no longer holds it. What needs the
        // exact value can't run there and is on trust, behind the own-store proof (`E566`); what a
        // section can still show about itself stays: `lamport_bound`, and `rising` below.
        let lam = |x: RawId| -> R<Option<u64>> {
            match g.lamport_of(x) {
                Some(l) => Ok(Some(l)),
                None if g.compacted(x) => Ok(None),
                None => Err(bad()),
            }
        };
        // a stored LWW key is never above its event's lamport, or that lamport's ceiling
        let key_ok = |key: u64, x: RawId| -> R<bool> {
            Ok(match lam(x)? {
                Some(l) => key <= l,
                None => g.lamport_ceiling(x).is_none_or(|c| key <= c),
            })
        };
        // a stored existence lamport is its event's exactly, or within what's known of it
        let rising = std::cell::RefCell::new(Vec::<(u64, u64, u64)>::new());
        let exact_ok = |lamport: u64, x: RawId| -> R<bool> {
            rising.borrow_mut().push((x.agent, x.seq, lamport));
            Ok(match lam(x)? {
                Some(l) => lamport == l,
                None => lamport >= x.seq && g.lamport_ceiling(x).is_none_or(|c| lamport <= c),
            })
        };
        let elems = sec.folded().ok_or_else(bad)?;
        // every slot is an element's insert or one of its moves: count before expanding
        let mut total: u64 = 0;
        for r in &sec.runs {
            let first = raw(r.start);
            ok(first
                .seq
                .checked_add(r.len)
                .is_some_and(|end| end <= g.next_seq(first.agent)))?;
            total = total.checked_add(r.len).ok_or_else(bad)?;
        }
        let mut want: u64 = elems.len() as u64;
        for e in &elems {
            want = want.checked_add(e.moves.len() as u64).ok_or_else(bad)?;
        }
        ok(total == want)?;
        // slot → element
        let mut elem_of: BTreeMap<RawId, RawId> = BTreeMap::new();
        let mut prev_elem: Option<RawId> = None;
        for e in &elems {
            let id = raw(e.id);
            ok(prev_elem.is_none_or(|p| p < id))?; // ascending across pieces too
            prev_elem = Some(id);
            ok(elem_of.insert(id, id).is_none())?;
            for m in &e.moves {
                ok(elem_of.insert(raw(*m), id).is_none())?;
            }
        }
        // the list order, expanded, with each slot's index
        let mut order: Vec<SlotAt> = Vec::with_capacity(total as usize);
        let mut index: BTreeMap<RawId, usize> = BTreeMap::new();
        for r in &sec.runs {
            let first = raw(r.start);
            let ro = match r.right {
                RightOrigin::Elem(e) => Some(raw(e)),
                RightOrigin::End => None,
            };
            for k in 0..r.len {
                let id = RawId::new(first.agent, first.seq + k);
                let (parent, side) = match (k, r.place) {
                    (0, Some(p)) => (
                        p.parent.map_or(ROOT, raw),
                        if p.side == CSide::Left {
                            KSide::Left
                        } else {
                            KSide::Right
                        },
                    ),
                    _ => (
                        RawId::new(id.agent, id.seq.checked_sub(1).ok_or_else(bad)?),
                        KSide::Right,
                    ),
                };
                ok(elem_of.contains_key(&id))?;
                ok(index.insert(id, order.len()).is_none())?;
                order.push(SlotAt {
                    id,
                    parent,
                    side,
                    ro,
                });
            }
        }
        // placements: parents and right origins are slots, earlier by lamport; a left child's
        // parent is its right origin
        for s in &order {
            let l = lam(s.id)?;
            // earlier by lamport where both are known; else what's still true of an event in
            // another's past: on one agent's line a lower seq, and C being causally closed, an
            // event below the prefix has its past below it too
            let earlier = |o: RawId| -> R<bool> {
                Ok(match (lam(o)?, l) {
                    (Some(a), Some(b)) => a < b,
                    _ => {
                        (o.agent != s.id.agent || o.seq < s.id.seq)
                            && (!g.compacted(s.id) || g.compacted(o))
                    }
                })
            };
            if s.parent != ROOT {
                ok(index.contains_key(&s.parent) && earlier(s.parent)?)?;
            }
            if let Some(r) = s.ro {
                ok(index.contains_key(&r) && earlier(r)?)?;
            }
            if s.side == KSide::Left {
                ok(s.ro == Some(s.parent) && s.parent != ROOT)?;
            }
        }
        let mut slots = if reintegrate {
            Self::reintegrated(&order, &elem_of, g)?
        } else {
            Self::verified(&order, &index)?
        };
        // the elements
        let mut root = ListRoot::default();
        let hb = hb_of(g);
        for e in &elems {
            let id = raw(e.id);
            ok(list_key_ok(&e.key))?;
            ok(key_ok(e.ins_key, id)?)?;
            let ins: (Stamp, RawId) = ((e.ins_key, id.agent), id);
            let pos = match &e.pos {
                Some(w) => {
                    let p = raw(w.id);
                    ok(e.moves.binary_search(&w.id).is_ok() && key_ok(w.key, p)?)?;
                    let st = ((w.key, p.agent), p);
                    ok(st > ins)?;
                    st
                }
                None => ins,
            };
            let val_w = match &e.val {
                Some(w) => {
                    let v = raw(w.id);
                    ok(key_ok(w.key, v)?)?;
                    let st = ((w.key, v.agent), v);
                    ok(st > ins)?;
                    st
                }
                None => ins,
            };
            let mut dels = BTreeMap::new();
            let mut undels = BTreeMap::new();
            let mut drops = BTreeMap::new();
            // an undel's set: deletes of this element, each in the undel's past. Whether a
            // delete is covered is derived from the sets, never stored
            let mut named: std::collections::BTreeSet<RawId> = std::collections::BTreeSet::new();
            let mut held: Vec<RawId> = e.dels.iter().map(|x| raw(x.id)).collect();
            held.sort_unstable();
            let skip = false;
            for u in &e.undels {
                let ui = raw(u.id);
                ok(exact_ok(u.lamport, ui)?)?;
                let mut cover = Vec::with_capacity(u.cover.len());
                for c in &u.cover {
                    let d = raw(*c);
                    // (the binary search's probes: at most ⌈log2(D + 1)⌉)
                    bench_count!(CkptImportCover, usize::BITS - held.len().leading_zeros());
                    // a carried ID names a delete of this element in the undel's past, or the
                    // checkpoint is refused (`MPCE-E563` at record 1): an undel carrying a delete
                    // that isn't held would leave a later arrival of it uncovered here and covered
                    // where the undel came after it (`a_checkpoint_carrying_an_unheld_delete_is_refused`)
                    if !skip {
                        ok(held.binary_search(&d).is_ok()
                            && (planted_ck!(CkptCoveredFlag) || hb(d, ui)))?;
                    }
                    if !planted_ck!(CkptCoveredFlag) {
                        named.insert(d);
                    }
                    cover.push(d);
                }
                undels.insert(ui, ((u.lamport, ui.agent), cover.into_boxed_slice()));
            }
            for d in &e.dels {
                let di = raw(d.id);
                ok(exact_ok(d.lamport, di)?)?;
                dels.insert(di, ((d.lamport, di.agent), named.contains(&di)));
            }
            for d in &e.drops {
                let di = raw(d.id);
                ok(exact_ok(d.lamport, di)?)?;
                drops.insert(di, (d.lamport, di.agent));
            }
            let mut restores = BTreeMap::new();
            for x in &e.restores {
                ok(g.has(raw(x.write)) && g.has(raw(x.restored)))?;
                restores.insert(raw(x.write), raw(x.restored));
            }
            let key = Key::checked(e.key.clone());
            let mut el = Elem {
                key: key.clone(),
                ins,
                pos,
                val: (val_w.0, val_w.1, to_value(&e.value)),
                dels,
                undels,
                drops,
                restores,
                ex: None,
            };
            // the existence cache, built once from the element's finished maps (O(its history))
            el.ex = el.cache_by_scan();
            root.elems.insert(id, el);
            let v = root.by_key.entry_or_insert_with(&key, Vec::new);
            let at = v.partition_point(|x| *x < ins);
            v.insert(at, ins);
        }
        // an agent's existence lamports rise at least one per seq (`Graph::lamport_ceiling`'s
        // reason), which holds below the prefix too: this section's, in seq order
        let mut rising = rising.into_inner();
        rising.sort_unstable();
        ok(rising.windows(2).all(|w| {
            w[0].0 != w[1].0
                || w[1]
                    .2
                    .checked_sub(w[0].2)
                    .is_some_and(|d| d >= w[1].1.saturating_sub(w[0].1))
        }))?;
        // the shown bits, from the registers (a slot is shown iff it is its element's winning
        // position, the element is live, and it is its key's shown element), and the placed bits
        // (the same, not dropped in place of live: `ListRoot::placed_elem`)
        let mut seq: Vec<(RawId, RawId, bool, bool)> = Vec::with_capacity(order.len());
        for s in &order {
            let e = *elem_of.get(&s.id).ok_or_else(bad)?;
            let el = root.elems.get(&e).ok_or_else(bad)?;
            seq.push((
                s.id,
                e,
                root.shown_slot(el) == Some(s.id),
                root.placed_slot(el) == Some(s.id),
            ));
        }
        if reintegrate {
            // the oracle's order is integration's: it must be the stored one
            ok(slots
                .seq
                .iter_with_elem()
                .map(|(s, _)| s)
                .eq(order.iter().map(|s| s.id)))?;
            for (s, _, on, placed) in &seq {
                slots.seq.set_shown(*s, *on);
                slots.seq.set_placed(*s, *placed);
            }
        } else {
            if planted_ck!(CkptLabelOrder) {
                // planted: the first two slots of the order swap labels
                if seq.len() > 1 {
                    seq.swap(0, 1);
                }
            }
            slots.seq = slots.tour(&seq)?;
        }
        root.slots = slots;
        // the meter's by-difference counters, counted whole
        root.slots.recount_children();
        root.extra_bytes = root.elems.iter().map(|(_, e)| e.own_heap()).sum::<u64>()
            + root
                .by_key
                .values()
                .map(|v| (v.capacity() * std::mem::size_of::<(Stamp, RawId)>()) as u64)
                .sum::<u64>();
        Ok(root)
    }

    /// The tree from the list order, verified (module docs): children lists in list order, each
    /// in FugueMax's sibling order, and the list the tree's in-order walk.
    fn verified(order: &[SlotAt], index: &BTreeMap<RawId, usize>) -> R<Slots> {
        let mut slots = Slots::default();
        for s in order {
            slots.nodes.insert(
                s.id,
                Node {
                    ro: s.ro,
                    left: Vec::new(),
                    right: Vec::new(),
                },
            );
        }
        for s in order {
            let n = slots.nodes.get_mut(&s.parent).ok_or_else(bad)?;
            if s.side == KSide::Left {
                n.left.push(s.id)
            } else {
                n.right.push(s.id)
            }
        }
        let pos = |x: Option<RawId>| -> R<usize> {
            match x {
                None => Ok(usize::MAX),
                Some(r) => index.get(&r).copied().ok_or_else(bad),
            }
        };
        for (_, n) in slots.nodes.iter() {
            // left siblings by ID; right siblings: the later right origin first, then by ID
            ok(n.left.windows(2).all(|w| matches!(w, [a, b] if a < b)))?;
            for w in n.right.windows(2) {
                let [a, b] = w else { continue };
                let (ra, rb) = (
                    pos(slots.nodes.get(a).ok_or_else(bad)?.ro)?,
                    pos(slots.nodes.get(b).ok_or_else(bad)?.ro)?,
                );
                ok(ra > rb || (ra == rb && a < b))?;
            }
        }
        // the in-order walk is the list
        let walk = slots.walk_unchecked()?;
        ok(walk.len() == order.len() && walk.iter().zip(order).all(|(w, s)| w.id == s.id))?;
        Ok(slots)
    }

    fn reintegrated(_order: &[SlotAt], _elem_of: &BTreeMap<RawId, RawId>, _g: &Graph) -> R<Slots> {
        Err(bug("the re-integration oracle is test-only"))
    }
}

impl Slots {
    /// The tree's Euler tour as a slot order (a checkpoint's load, after `verified`): every
    /// slot's open token (if it has left children), its left children's tours, its slot token,
    /// its right children's tours and its close token (if it has right children), in O(n). The slot tokens take `seq`'s entries, in order: `seq`
    /// is the list (the walk `verified` checked) with each slot's element, shown bit and placed bit.
    fn tour(&self, seq: &[(RawId, RawId, bool, bool)]) -> R<SlotSeq> {
        enum V {
            Enter(RawId),
            Token(Tok, RawId),
        }
        let mut b = TourBuilder::new(seq.len().saturating_mul(3));
        let mut slots = seq.iter();
        let mut stack = vec![V::Enter(ROOT)];
        // as `walk_unchecked`: every slot is entered from its one parent
        let mut budget = self.nodes.len().saturating_mul(4).saturating_add(2);
        while let Some(v) = stack.pop() {
            budget = budget.checked_sub(1).ok_or_else(bad)?;
            match v {
                V::Token(Tok::Slot, _) => {
                    // the slot's place in the list: its element, shown and placed bits, from `seq`
                    let (s, e, on, placed) = slots.next().ok_or_else(bad)?;
                    b.push(Tok::Slot, *s, *e, *on, *placed).ok_or_else(bad)?;
                }
                V::Token(t, x) => b.push(t, x, x, false, false).ok_or_else(bad)?,
                V::Enter(x) => {
                    let n = self.nodes.get(&x).ok_or_else(bad)?;
                    if x != ROOT && !n.right.is_empty() {
                        stack.push(V::Token(Tok::Close, x));
                    }
                    for &c in n.right.iter().rev() {
                        stack.push(V::Enter(c));
                    }
                    if x != ROOT {
                        stack.push(V::Token(Tok::Slot, x));
                    }
                    for &c in n.left.iter().rev() {
                        stack.push(V::Enter(c));
                    }
                    if x != ROOT && !n.left.is_empty() {
                        stack.push(V::Token(Tok::Open, x));
                    }
                }
            }
        }
        ok(slots.next().is_none())?;
        Ok(b.finish())
    }

    /// [`Slots::walk`] without the length check (the verification compares it).
    fn walk_unchecked(&self) -> R<Vec<SlotAt>> {
        enum V {
            Enter(RawId, RawId, KSide),
            Emit(RawId, RawId, KSide),
        }
        let mut out = Vec::new();
        let mut stack = vec![V::Enter(ROOT, ROOT, KSide::Right)];
        // a malformed tree can't loop: every slot is entered from its one parent
        let mut budget = self.nodes.len().saturating_mul(2).saturating_add(2);
        while let Some(v) = stack.pop() {
            budget = budget.checked_sub(1).ok_or_else(bad)?;
            match v {
                V::Emit(x, p, side) => out.push(SlotAt {
                    id: x,
                    parent: p,
                    side,
                    ro: self.nodes.get(&x).ok_or_else(bad)?.ro,
                }),
                V::Enter(x, p, side) => {
                    let n = self.nodes.get(&x).ok_or_else(bad)?;
                    for &c in n.right.iter().rev() {
                        stack.push(V::Enter(c, x, KSide::Right));
                    }
                    if x != ROOT {
                        stack.push(V::Emit(x, p, side));
                    }
                    for &c in n.left.iter().rev() {
                        stack.push(V::Enter(c, x, KSide::Left));
                    }
                }
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------
// maps

fn keyw_of(k: &str, w: &KeyW) -> R<MapKeyWrite> {
    let kind = match (&w.value, w.root) {
        (Some(v), _) => MapKeyKind::Value(to_content(v)),
        (None, true) => MapKeyKind::Nested,
        (None, false) => MapKeyKind::Delete,
    };
    Ok(MapKeyWrite::new(
        k.to_owned(),
        eid(w.id)?,
        w.st.0,
        kind,
        w.restores.map(eid).transpose()?,
    ))
}

fn keys_of(m: &MapRoot) -> R<Vec<MapKeyWrite>> {
    let mut out = Vec::with_capacity(m.keys.len());
    for (k, w) in m.keys.iter() {
        out.push(keyw_of(&k, w)?);
    }
    Ok(out)
}

/// One key's winning write, checked (module docs).
fn keyw_in(k: &MapKeyWrite, g: &Graph) -> R<KeyW> {
    ok(map_key_ok(&k.key))?;
    let id = raw(k.id);
    ok(match g.lamport_of(id) {
        Some(l) => k.lww_key <= l,
        None => g.compacted(id) && g.lamport_ceiling(id).is_none_or(|c| k.lww_key <= c),
    })?;
    if let Some(r) = k.restores {
        ok(g.has(raw(r)))?;
    }
    let (value, root) = match &k.kind {
        MapKeyKind::Delete => (None, false),
        MapKeyKind::Value(v) => (Some(to_value(v)), false),
        MapKeyKind::Nested => (None, true),
        #[allow(unreachable_patterns)]
        _ => return Err(bad()),
    };
    Ok(KeyW {
        st: (k.lww_key, id.agent),
        id,
        value,
        root,
        restores: k.restores.map(raw),
    })
}

fn keys_in(keys: &[MapKeyWrite], g: &Graph, into: &mut MapRoot) -> R<()> {
    let mut prev: Option<&str> = None;
    for k in keys {
        // ascending by bytes across pieces too
        ok(prev.is_none_or(|p| p.as_bytes() < k.key.as_bytes()))?;
        prev = Some(&k.key);
        into.put(k.key.as_str(), keyw_in(k, g)?);
    }
    Ok(())
}

impl MapRoot {
    /// This root as its checkpoint section.
    pub(crate) fn export(&self) -> R<MapSection> {
        let keys = keys_of(self)?;
        let mut nested = Vec::with_capacity(self.nested.len());
        for (id, n) in self.nested.iter() {
            nested.push(NestedMap::new(eid(*id)?, n.key.clone(), keys_of(&n.map)?));
        }
        Ok(MapSection::new(keys, nested))
    }

    /// The root a checkpoint section describes, checked: every write an event, no key above
    /// its lamport, a nested-root key naming a nested root made at that key.
    pub(crate) fn import(sec: &MapSection, g: &Graph) -> R<MapRoot> {
        let mut m = MapRoot::default();
        keys_in(&sec.keys, g, &mut m)?;
        let roots = sec.folded().ok_or_else(bad)?;
        let mut prev: Option<RawId> = None;
        for n in &roots {
            let id = raw(n.id);
            ok(prev.is_none_or(|p| p < id) && g.has(id) && map_key_ok(&n.key))?;
            prev = Some(id);
            let mut inner = MapRoot::default();
            keys_in(&n.keys, g, &mut inner)?;
            ok(inner.keys.values().all(|w| !w.root))?;
            let nested = Nested {
                key: n.key.clone(),
                map: inner,
            };
            m.nested.insert(id, nested);
        }
        for (k, w) in m.keys.iter() {
            if w.root {
                ok(m.nested.get(&w.id).is_some_and(|n| n.key == k))?;
            }
        }
        Ok(m)
    }
}
