//! **The structured check.** Every structured op of an update
//! (or a loaded record) is checked against this document plus what the update's earlier runs
//! make, before anything changes:
//! - its root is a list (or map) root of this schema (`MPCE-E191`, `E192`);
//! - every element and slot it names is an element or slot **of its root** (held, or made by
//!   the update first): else `MissingDeps` if this replica doesn't hold the event, `E174`
//!   otherwise;
//! - the host's hook sees each op (`OpView`).
//!
//! The causal past of an op in an update is the closure of its run's parents, asked by
//! `Doc::ref_in_past`: cheap exact cases first, then a capped walk over the graph and the
//! update's own runs (past the cap, `E960`).
//!
//! **Local ops** name keys and are lowered to IDs here: `After(k)` is just
//! after k's position slot, `Before(k)` just after the slot before it (tombstones included),
//! `End` after the last slot, `Start` at the start; the right origin is the next slot after the
//! left one. Each op takes one seq and is applied as it is made, so a
//! change's later ops see its earlier ones.

use std::collections::{BTreeMap, BTreeSet};

use crate::codec::{
    ContentValue, ElemOpKind, EventRun, LeftOrigin, ListElemOp, ListInsert, ListMove, ListSet,
    MapWrite, RightOrigin, Segment, Side as CSide,
};

use super::*;
use crate::lists::{code, list_key_ok, map_key_ok, op_refusal, KSide, LOp, Ops, SRoot, Stamp};
use crate::schema::OpOrigin;
use crate::structured::{ListOp, MapOp, Place, MAX_UNDEL_COVER};

pub(super) fn to_value(v: &ContentValue) -> Value {
    crate::lists::ckpt::to_value(v)
}

pub(super) fn to_content(v: &Value) -> ContentValue {
    match v {
        Value::Str(s) => ContentValue::Str(s.clone()),
        _ => ContentValue::Null,
    }
}

fn left_of(o: &LeftOrigin) -> Option<RawId> {
    match o {
        LeftOrigin::Start => None,
        LeftOrigin::Elem(e) => Some(raw(*e)),
    }
}

fn right_of(o: &RightOrigin) -> Option<RawId> {
    match o {
        RightOrigin::End => None,
        RightOrigin::Elem(e) => Some(raw(*e)),
    }
}

fn kside(s: CSide) -> KSide {
    if s == CSide::Left {
        KSide::Left
    } else {
        KSide::Right
    }
}

fn cside(s: KSide) -> CSide {
    if s == KSide::Left {
        CSide::Left
    } else {
        CSide::Right
    }
}

fn lorigin(x: Option<RawId>) -> R<LeftOrigin> {
    Ok(match x {
        None => LeftOrigin::Start,
        Some(e) => LeftOrigin::Elem(eid(e)?),
    })
}

fn rorigin(x: Option<RawId>) -> R<RightOrigin> {
    Ok(match x {
        None => RightOrigin::End,
        Some(e) => RightOrigin::Elem(eid(e)?),
    })
}

/// A segment's op in the structured layer's terms (wire form: IDs only).
pub(super) enum SOp {
    List(LOp),
    /// A map write; `root`: a new nested root; `nested`: inside that nested root.
    Map {
        key: String,
        value: Option<Value>,
        root: bool,
        nested: Option<RawId>,
    },
}

/// The structured layer's op for a decoded structured segment (`None` for text segments).
pub(super) fn sop_of(seg: &Segment) -> Option<SOp> {
    Some(match seg {
        Segment::ListInsert(x) => SOp::List(LOp::Insert {
            key: Key::checked(x.key.clone()),
            left: left_of(&x.left),
            right: right_of(&x.right),
            side: kside(x.side),
            value: to_value(&x.value),
        }),
        Segment::ListMove(x) => SOp::List(LOp::Move {
            elem: raw(x.elem),
            left: left_of(&x.left),
            right: right_of(&x.right),
            side: kside(x.side),
        }),
        Segment::ListSet(x) => SOp::List(LOp::Set {
            elem: raw(x.elem),
            value: to_value(&x.value),
        }),
        Segment::ListElem(x) => SOp::List(match x.kind {
            ElemOpKind::Delete => LOp::Delete { elem: raw(x.elem) },
            ElemOpKind::Undel => LOp::Undel {
                elem: raw(x.elem),
                cover: x.cover.iter().map(|c| raw(*c)).collect(),
            },
            ElemOpKind::Drop => LOp::Drop { elem: raw(x.elem) },
            #[allow(unreachable_patterns)]
            _ => return None,
        }),
        Segment::Map(x) => SOp::Map {
            key: x.key.clone(),
            value: x.value.as_ref().map(to_value),
            root: x.new_root,
            nested: x.nested.map(raw),
        },
        _ => return None,
    })
}

/// The codec segment of a list op (root index `root` into the document's table).
fn seg_of(root: u32, op: &LOp, anchored: bool, restores: Option<EventId>) -> R<Segment> {
    Ok(match op {
        LOp::Insert {
            key,
            left,
            right,
            side,
            value,
        } => Segment::list_insert(
            ListInsert::new(
                root,
                lorigin(*left)?,
                rorigin(*right)?,
                cside(*side),
                key.as_str().to_owned(),
                to_content(value),
            )
            .with_restores(restores),
        ),
        LOp::Move {
            elem,
            left,
            right,
            side,
        } => Segment::ListMove(
            ListMove::new(
                root,
                eid(*elem)?,
                lorigin(*left)?,
                rorigin(*right)?,
                cside(*side),
                anchored,
            )
            .with_restores(restores),
        ),
        LOp::Set { elem, value } => Segment::ListSet(
            ListSet::new(root, eid(*elem)?, to_content(value)).with_restores(restores),
        ),
        LOp::Delete { elem } => Segment::ListElem(
            ListElemOp::new(root, ElemOpKind::Delete, eid(*elem)?).with_restores(restores),
        ),
        LOp::Undel { elem, cover } => Segment::ListElem(
            ListElemOp::new(root, ElemOpKind::Undel, eid(*elem)?)
                .with_restores(restores)
                .with_cover(cover.iter().map(|c| eid(*c)).collect::<R<Vec<_>>>()?),
        ),
        LOp::Drop { elem } => Segment::ListElem(
            ListElemOp::new(root, ElemOpKind::Drop, eid(*elem)?).with_restores(restores),
        ),
    })
}

/// An undel made earlier in the update: its ID and carried set, sorted.
type PendUndel = (RawId, Vec<RawId>);

/// The steps an update's structured ops cost at the door, which its sender pays: `undo`, the
/// undo-redo steps its writes force; `past`, the in-past writes its restores replay; `vv`, the
/// `in_past` calls its writes' version vectors ask at apply. All three counts are 0 for an
/// update with no such op.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StructSteps {
    pub(super) undo: u64,
    pub(super) past: u64,
    pub(super) vv: u64,
}

impl StructSteps {
    /// `charge` is built where its callers are (the check and the recheck,
    /// `Doc::check_decoded_inner` and `Doc::apply_inner`): test or `unstable-multi-writer`.
    #[cfg(feature = "unstable-multi-writer")]
    pub(super) fn charge(self, plan: &mut crate::graph::Plan, m: u64) {
        let n = self.undo.saturating_add(self.past).saturating_add(self.vv);
        let step_units = crate::graph::work::walk_units(n, m);
        plan.units = plan.units.saturating_add(step_units);
        plan.charge = plan.charge.saturating_add(step_units);
    }
}

/// What the update being checked makes, per root, ahead of the document.
#[derive(Default)]
struct SPending {
    /// the steps counted so far (`StructSteps`)
    steps: StructSteps,
    /// slots made (inserts and moves): slot → its element
    slots: BTreeMap<(usize, RawId), RawId>,
    /// elements inserted: elem → key
    elems: BTreeMap<(usize, RawId), Key>,
    /// the same by key: (root, key) → elems (a key check per insert, never a scan of the update)
    by_key: BTreeMap<(usize, Key), Vec<RawId>>,
    /// drops made: elem → drop IDs
    drops: BTreeMap<(usize, RawId), Vec<RawId>>,
    /// deletes made: elem → delete IDs (an undel later in the update may cover them)
    dels: BTreeMap<(usize, RawId), Vec<RawId>>,
    /// undels made: elem → (undel ID, its carried set, sorted) (a later undel of the update's
    /// author may leave out what they cover)
    undels: BTreeMap<(usize, RawId), Vec<PendUndel>>,
    /// nested map roots made
    roots: BTreeSet<(usize, RawId)>,
}

/// The hook's view of an op's causal past (structured ops).
struct SPast {
    author: AgentId,
    event: EventId,
    origin: OpOrigin,
}

impl crate::sealed::Sealed for SPast {}

impl CausalPast for SPast {
    fn author(&self) -> AgentId {
        self.author
    }
    fn event(&self) -> EventId {
        self.event
    }
    fn origin(&self) -> OpOrigin {
        self.origin
    }
}

/// Whether a structured root of kind `k` takes segment `seg`.
fn kind_takes(k: RootKind, seg: &Segment) -> bool {
    match seg {
        Segment::Map(_) => k == RootKind::Map,
        _ => k == RootKind::MovableList,
    }
}

impl Doc {
    /// The root index and kind of a segment's root (`names`: its body's table).
    fn sroot<'n>(&self, names: &'n [String], seg: &Segment) -> R<(usize, &'n str)> {
        let name = seg
            .root()
            .and_then(|r| names.get(r as usize))
            .ok_or(bug("segment root outside the table"))?;
        let i = self
            .texts
            .index(name)
            .ok_or_else(|| Refusal::NoRoot { root: name.clone() })?;
        let k = self.texts.kinds.get(i).copied().ok_or(bug("root kind"))?;
        // tests only, never shipped: the kind check removed, so the shipped-library row
        // (tests/structured_segment_at_text_root_release.rs) must fail on its message
        let unguarded = false;
        if !unguarded && !kind_takes(k, seg) {
            return Err(Refusal::WrongKind { root: name.clone() });
        }
        Ok((i, name.as_str()))
    }

    /// Check the structured ops of `runs` (in a causal order) against this document plus what
    /// the runs before them make. Nothing changes. See the module docs.
    /// `in_s`: the S the runs were admitted under, so in each one's past: the graph's S live, at a
    /// load the S each record was written with (the final one holds events concurrent with it).
    pub(super) fn check_struct(
        &self,
        names: &[String],
        runs: &[&EventRun],
        origin: OpOrigin,
        causal: bool,
        plan: Option<&super::causal_plan::Plans>,
        in_s: &dyn Fn(RawId) -> bool,
    ) -> R<StructSteps> {
        let hook = self
            .config
            .hook
            .as_ref()
            .filter(|_| !matches!(origin, OpOrigin::Store | OpOrigin::Relay));
        if !runs
            .iter()
            .any(|r| r.segments.iter().any(Segment::is_structured))
        {
            return Ok(StructSteps::default());
        }
        let g = &self.store.graph;
        // a past query past the walk cap: the update is over budget, refused after the op
        let over: std::cell::Cell<Option<Refusal>> = std::cell::Cell::new(None);
        // the update's runs as pending changes on the graph (`not_in_root`'s view, as check_text's)
        // (the one view, `pending_view`, as integration's)
        let decoded = pending_runs(runs);
        let view = pending_view(g, &decoded);
        let mut pend = SPending {
            ..SPending::default()
        };
        // E199's cheap exact cases, run by run in this causal order (as check_text's)
        let mut head = crate::graph::causal::Head::new(g);
        let lam_of = |x: RawId| -> Option<u64> {
            g.lamport_of(x).or_else(|| {
                runs.iter().find_map(|r| {
                    let (s0, n) = (r.seq.get(), r.len()?);
                    (r.agent.get() == x.agent && x.seq >= s0 && x.seq - s0 < n)
                        .then(|| r.lamport.get() + (x.seq - s0))
                })
            })
        };
        for (run, d) in runs.iter().zip(&decoded) {
            let run_past = head.take(g, d.agent, d.start, d.end(), &d.parents);
            // whether this run's past holds S, once checked (an unreadable lamport's decision)
            let holds: std::cell::Cell<Option<bool>> = std::cell::Cell::new(None);
            let mut seq = run.seq.get();
            for (i, seg) in run.segments.iter().enumerate() {
                if !seg.is_structured() {
                    seq = seq.saturating_add(seg.len());
                    continue;
                }
                let (root, name) = self.sroot(names, seg)?;
                let me = RawId::new(run.agent.get(), seq);
                let lamport_here = run
                    .lamport
                    .get()
                    .saturating_add(seq.saturating_sub(run.seq.get()));
                // whether a key's or an anchor's event is in the op's past: metered like E199's
                // (a load re-checks what was admitted: past the cap it isn't refused)
                let in_past = |x: RawId| -> bool {
                    match self.ref_in_past(
                        &view,
                        &head,
                        run_past,
                        run,
                        &d.parents,
                        seq,
                        lamport_here,
                        x,
                        &mut crate::meter::FastPathHits::default(),
                        plan,
                        RefQuery::Unnamed,
                        causal,
                        &holds,
                        in_s,
                    ) {
                        Ok(b) => b,
                        Err(e) => {
                            // refused after the op, whatever the op would have said (the capped
                            // walk over budget, unless planted off; a planned walk's bound fault).
                            // An unreadable lamport outside a past holding S is typed at a load too
                            // (every lamport reader returns `None` for it, never a stand-in value).
                            let unread = matches!(e, Refusal::Invariant { name } if name == crate::graph::check::UNREAD_LAMPORT_OUTSIDE_S);
                            if unread
                                || (causal
                                    && !(matches!(e, Refusal::Budget { .. })
                                        && planted_s!(self, NoDoorWalkCap)))
                            {
                                let first = over.take();
                                over.set(first.or(Some(e)));
                            }
                            false
                        }
                    }
                };
                let ref_past = |x: RawId| -> R<()> {
                    if !causal {
                        return Ok(());
                    }
                    match self.ref_in_past(
                        &view,
                        &head,
                        run_past,
                        run,
                        &d.parents,
                        seq,
                        lamport_here,
                        x,
                        &mut crate::meter::FastPathHits::default(),
                        plan,
                        RefQuery::Named,
                        causal,
                        &holds,
                        in_s,
                    )? {
                        true => Ok(()),
                        false => Err(Refusal::RefNotInPast {
                            event: eid(x)?,
                            spent: crate::refusal::WorkSpent::ZERO,
                        }),
                    }
                };
                // a re-based write (LWW key below its lamport) refused only because the
                // re-base's parents overstate its author's past gets a typed reason: every
                // conflicting event in the op's past has a lamport ≥ the key (unseen by the author)
                let lam = run
                    .lamport
                    .get()
                    .saturating_add(seq.saturating_sub(run.seq.get()));
                let lww_key = lam.saturating_sub(seg.lww_delta());
                let typed = |conflicts: &[RawId],
                             plain: crate::refusal::Code,
                             concurrent: crate::refusal::Code|
                 -> crate::refusal::Code {
                    if seg.lww_delta() > 0
                        && !conflicts.is_empty()
                        && conflicts
                            .iter()
                            .all(|&c| lam_of(c).is_some_and(|l| l >= lww_key))
                    {
                        concurrent
                    } else {
                        plain
                    }
                };
                let keys_past = |rname: &str, key: &Key| -> bool {
                    let Some(r) = self.texts.index(rname) else {
                        return false;
                    };
                    let held = self
                        .structs
                        .list(r)
                        .is_some_and(|l| l.elems_of_key(key).into_iter().any(&in_past));
                    held || pend
                        .by_key
                        .get(&(r, key.clone()))
                        .is_some_and(|v| v.iter().any(|e| in_past(*e)))
                };
                let past = SPast {
                    author: run.agent,
                    event: eid(me)?,
                    origin,
                };
                match seg {
                    Segment::Map(x) => {
                        if !map_key_ok(&x.key) {
                            return Err(op_refusal(name, i, code::BAD_KEY));
                        }
                        // an edit inside a nested root names a nested root of this map
                        if let Some(n) = x.nested {
                            let n = raw(n);
                            let held = self.structs.map(root).is_some_and(|m| m.has_nested(n));
                            if !held && !pend.roots.contains(&(root, n)) {
                                return Err(self.not_in_root(n, &view));
                            }
                            ref_past(n)?;
                        }
                        if x.new_root {
                            pend.roots.insert((root, me));
                        }
                        if let Some(h) = hook {
                            match &x.value {
                                Some(v) => h.check(
                                    i,
                                    OpView::MapSet {
                                        root: name,
                                        key: &x.key,
                                        value: &to_value(v),
                                    },
                                    &past,
                                )?,
                                None => h.check(i, OpView::Other { root: name }, &past)?,
                            }
                        }
                    }
                    _ => {
                        let list = self.structs.list(root).ok_or(bug("a list root's state"))?;
                        let slot_ok =
                            |s: RawId| list.has_slot(s) || pend.slots.contains_key(&(root, s));
                        let elem_ok =
                            |e: RawId| list.has_elem(e) || pend.elems.contains_key(&(root, e));
                        let key_of = |e: RawId| -> Option<Key> {
                            list.elem(e)
                                .map(|x| x.key.clone())
                                .or_else(|| pend.elems.get(&(root, e)).cloned())
                        };
                        let origins = |l: &LeftOrigin, r: &RightOrigin| -> R<()> {
                            for s in [left_of(l), right_of(r)].into_iter().flatten() {
                                if !slot_ok(s) {
                                    return Err(self.not_in_root(s, &view));
                                }
                                ref_past(s)?;
                            }
                            Ok(())
                        };
                        let target = |e: RawId| -> R<()> {
                            if elem_ok(e) {
                                ref_past(e)
                            } else {
                                Err(self.not_in_root(e, &view))
                            }
                        };
                        match seg {
                            Segment::ListInsert(x) => {
                                origins(&x.left, &x.right)?;
                                if !list_key_ok(&x.key) {
                                    return Err(op_refusal(name, i, code::BAD_KEY));
                                }
                                let key = Key::checked(x.key.clone());
                                if keys_past(name, &key) {
                                    let mut conflicts: Vec<RawId> = list
                                        .elems_of_key(&key)
                                        .into_iter()
                                        .filter(|e| in_past(*e))
                                        .collect();
                                    conflicts.extend(
                                        pend.by_key
                                            .get(&(root, key.clone()))
                                            .into_iter()
                                            .flatten()
                                            .copied()
                                            .filter(|e| in_past(*e)),
                                    );
                                    return Err(op_refusal(
                                        name,
                                        i,
                                        typed(
                                            &conflicts,
                                            code::KEY_REUSED,
                                            code::KEY_REUSED_CONCURRENTLY,
                                        ),
                                    ));
                                }
                                if let Some(h) = hook {
                                    h.check(
                                        i,
                                        OpView::ListInsert {
                                            root: name,
                                            key: &key,
                                            value: &to_value(&x.value),
                                        },
                                        &past,
                                    )?;
                                }
                                pend.slots.insert((root, me), me);
                                pend.by_key.entry((root, key.clone())).or_default().push(me);
                                pend.elems.insert((root, me), key);
                            }
                            Segment::ListMove(x) => {
                                let e = raw(x.elem);
                                target(e)?;
                                origins(&x.left, &x.right)?;
                                if x.anchored && !planted_s!(self, MoveAfterDroppedAccepted) {
                                    if let Some(a) = left_of(&x.left).and_then(|s| {
                                        list.elem_of_slot(s)
                                            .or_else(|| pend.slots.get(&(root, s)).copied())
                                    }) {
                                        let mut drops = list.drops_of(a);
                                        drops.extend(
                                            pend.drops
                                                .get(&(root, a))
                                                .into_iter()
                                                .flatten()
                                                .copied(),
                                        );
                                        let seen: Vec<RawId> =
                                            drops.into_iter().filter(|d| in_past(*d)).collect();
                                        if !seen.is_empty() {
                                            return Err(op_refusal(
                                                name,
                                                i,
                                                typed(
                                                    &seen,
                                                    code::ANCHOR_DROPPED,
                                                    code::ANCHOR_DROPPED_CONCURRENTLY,
                                                ),
                                            ));
                                        }
                                    }
                                }
                                if let Some(h) = hook {
                                    h.check(i, OpView::Other { root: name }, &past)?;
                                }
                                pend.slots.insert((root, me), e);
                            }
                            Segment::ListSet(x) => {
                                let e = raw(x.elem);
                                target(e)?;
                                if let Some(h) = hook {
                                    let key = key_of(e).ok_or(bug("a checked element's key"))?;
                                    h.check(
                                        i,
                                        OpView::ListSet {
                                            root: name,
                                            key: &key,
                                            value: &to_value(&x.value),
                                        },
                                        &past,
                                    )?;
                                }
                            }
                            Segment::ListElem(x) => {
                                let e = raw(x.elem);
                                target(e)?;
                                // an undel's carried set, whoever sent it: a bounded set of
                                // deletes of this element, each in the op's causal past, or
                                // replicas diverge. A client's must also hold every delete of its
                                // author's own line (the exact set is the sync layer's compare,
                                // from the op's base: `E970`; a Relay may carry an undo's subset)
                                if x.kind == ElemOpKind::Undel && !planted_s!(self, ForgedCover) {
                                    if x.cover.len() > MAX_UNDEL_COVER {
                                        return Err(op_refusal(
                                            name,
                                            i,
                                            code::UNDEL_COVER_TOO_LARGE,
                                        ));
                                    }
                                    let pending = pend.dels.get(&(root, e));
                                    let skip = false;
                                    // each carried ID a delete of this element held here (or earlier
                                    // in this update), and in the op's past: so no undel this replica
                                    // admits names a delete it doesn't hold, and a delete always
                                    // arrives uncovered (`an_undel_naming_an_unheld_delete_is_refused`)
                                    for c in x.cover.iter().filter(|_| !skip) {
                                        let d = raw(*c);
                                        if !list.has_delete(e, d)
                                            && !pending.is_some_and(|v| v.contains(&d))
                                        {
                                            return Err(self.not_in_root(d, &view));
                                        }
                                        ref_past(d)?;
                                    }
                                    if matches!(origin, OpOrigin::Client | OpOrigin::Peer) {
                                        // the author's own earlier deletes the set leaves out
                                        let own = list
                                            .deletes_of(e)
                                            .into_iter()
                                            .chain(pending.into_iter().flatten().copied())
                                            .filter(|d| d.agent == me.agent && d.seq < me.seq);
                                        let mut missing = BTreeSet::new();
                                        for d in own {
                                            if x.cover.binary_search(&eid(d)?).is_err() {
                                                missing.insert(d);
                                            }
                                        }
                                        // only the UNCOVERED ones must be
                                        // carried: one an undel in the op's past already covers
                                        // may be left out (covered stays covered), and a set
                                        // naming covered ones too is a lagging client's (taken)
                                        if !missing.is_empty() {
                                            let held = list.undel_sets(e);
                                            let pend_u = pend.undels.get(&(root, e));
                                            let sets = || {
                                                held.iter().map(|(u, c)| (*u, *c)).chain(
                                                    pend_u
                                                        .into_iter()
                                                        .flatten()
                                                        .map(|(u, c)| (*u, &c[..])),
                                                )
                                            };
                                            // the author's own earlier undels: in the op's past by its line
                                            let mut covered = BTreeSet::new();
                                            for (_, c) in sets().filter(|(u, _)| {
                                                u.agent == me.agent && u.seq < me.seq
                                            }) {
                                                covered.extend(
                                                    c.iter()
                                                        .copied()
                                                        .filter(|d| missing.contains(d)),
                                                );
                                            }
                                            missing.retain(|d| !covered.contains(d));
                                            // others' undels carrying one still missing: by a past query
                                            for (u, c) in
                                                sets().filter(|(u, _)| u.agent != me.agent)
                                            {
                                                if missing.is_empty() {
                                                    break;
                                                }
                                                if c.iter().any(|d| missing.contains(d))
                                                    && in_past(u)
                                                {
                                                    for d in c {
                                                        missing.remove(d);
                                                    }
                                                }
                                            }
                                        }
                                        if !missing.is_empty() {
                                            return Err(op_refusal(
                                                name,
                                                i,
                                                code::RESTORE_COVER_MISMATCH,
                                            ));
                                        }
                                    }
                                    let mut carried: Vec<RawId> =
                                        x.cover.iter().map(|c| raw(*c)).collect();
                                    carried.sort_unstable();
                                    pend.undels
                                        .entry((root, e))
                                        .or_default()
                                        .push((me, carried));
                                }
                                if let Some(h) = hook {
                                    if x.kind == ElemOpKind::Drop {
                                        let key =
                                            key_of(e).ok_or(bug("a checked element's key"))?;
                                        h.check(
                                            i,
                                            OpView::ListDrop {
                                                root: name,
                                                key: &key,
                                            },
                                            &past,
                                        )?;
                                    } else {
                                        h.check(i, OpView::Other { root: name }, &past)?;
                                    }
                                }
                                if x.kind == ElemOpKind::Drop {
                                    pend.drops.entry((root, e)).or_default().push(me);
                                }
                                if x.kind == ElemOpKind::Delete {
                                    pend.dels.entry((root, e)).or_default().push(me);
                                }
                            }
                            _ => return Err(bug("a structured segment")),
                        }
                    }
                }
                if let Some(e) = over.take() {
                    return Err(e);
                }
                seq = seq.saturating_add(1);
            }
        }
        Ok(pend.steps)
    }

    /// Integrate one checked structured segment (event `id`, lamport `lamport`) into root
    /// `root`.
    pub(super) fn integrate_struct(
        &mut self,
        root: usize,
        id: RawId,
        lamport: u64,
        seg: &Segment,
        t: &mut Touched,
    ) -> R<()> {
        // a register write is ordered by its LWW key (the door checked delta ≤ lamport)
        let key = if planted_s!(self, OrderByRunLamport) {
            lamport
        } else {
            lamport.saturating_sub(seg.lww_delta())
        };
        let st: Stamp = (key, id.agent);
        let restores = seg.restores().map(raw);
        let op = sop_of(seg).ok_or(bug("a structured segment"))?;
        let Doc {
            structs, list_walk, ..
        } = self;
        match op {
            SOp::List(op) => {
                let l = structs.list_mut(root).ok_or(bug("a list root's state"))?;
                let a = l.apply(id, st, &op, restores, list_walk)?;
                t.push_list(root, a);
            }
            SOp::Map {
                key,
                value,
                root: new_root,
                nested,
            } => {
                let m = structs.map_mut(root).ok_or(bug("a map root's state"))?;
                let a = match (new_root, nested) {
                    (true, _) => m.apply_root(id, st, &key, restores)?,
                    (false, Some(target)) => {
                        m.apply_nested(id, st, target, &key, value, restores)?
                    }
                    (false, None) => m.apply(id, st, &key, value, restores)?,
                };
                t.push_map(root, a);
            }
        }
        Ok(())
    }

    /// The local list ops of edit `ei` on `root_name`, lowered, applied and appended to the
    /// change's segments (see the module docs). `take` allocates seqs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn edit_list(
        &mut self,
        agent: AgentId,
        ei: usize,
        root_name: &str,
        ops: &[ListOp],
        wstamps: &BTreeMap<(usize, usize), EventId>,
        seq: &mut u64,
        lamport_at: &dyn Fn(u64) -> u64,
        take: &dyn Fn(&mut u64, u64) -> R<u64>,
        segs: &mut Vec<(u64, Segment)>,
        t: &mut Touched,
    ) -> R<()> {
        let root = self.texts.index(root_name).ok_or_else(|| Refusal::NoRoot {
            root: root_name.to_owned(),
        })?;
        if self.texts.kinds.get(root) != Some(&RootKind::MovableList) {
            return Err(Refusal::WrongKind {
                root: root_name.to_owned(),
            });
        }
        let root32 = u32::try_from(root).map_err(|_| bug("root index"))?;
        let a = agent.get();
        for (oi, op) in ops.iter().enumerate() {
            let refuse = |c| op_refusal(root_name, oi, c);
            let list = self.structs.list(root).ok_or(bug("a list root's state"))?;
            // resolve a key that must name a known element (E861), not dropped (E866)
            let elem_of = |k: &Key| -> R<RawId> {
                let e = list.resolve(k).ok_or_else(|| refuse(code::UNKNOWN_KEY))?;
                if list.existence_of(e) == Some(Existence::Dropped) {
                    return Err(refuse(code::TARGET_DROPPED));
                }
                Ok(e)
            };
            let uncovered = |e: RawId| -> Vec<RawId> {
                if planted_s!(self, RestoreCoversCovered) {
                    list.deletes_of(e)
                } else if planted_s!(self, RestoreCoversOthersCovered) {
                    // planted: another author's covered deletes are covered again
                    let open = list.uncovered_deletes_of(e);
                    let mut v = list.deletes_of(e);
                    v.retain(|d| d.agent != a || open.binary_search(d).is_ok());
                    v
                } else {
                    list.uncovered_deletes_of(e)
                }
            };
            // lower a place to a left origin (E862: an anchor dropped in the past)
            let left_for = |p: &Place, moving: Option<RawId>| -> R<(Option<RawId>, bool)> {
                Ok(match p {
                    Place::Start => (None, false),
                    Place::End => (list.slots.last(), false),
                    Place::After(k) | Place::Before(k) => {
                        let e = list.resolve(k).ok_or_else(|| refuse(code::UNKNOWN_KEY))?;
                        if moving == Some(e) {
                            return Err(refuse(code::SELF_ANCHOR));
                        }
                        if list.existence_of(e) == Some(Existence::Dropped)
                            && !planted_s!(self, MoveAfterDroppedAccepted)
                        {
                            return Err(refuse(code::ANCHOR_DROPPED));
                        }
                        let el = list.elem(e).ok_or(bug("a resolved element"))?;
                        let slot = list.winner(e, Facet::Position).ok_or(bug("a position"))?;
                        let _ = el;
                        if matches!(p, Place::After(_)) {
                            if planted_s!(self, AnchorOnNearestLive) {
                                // the planted bug: the nearest live element at or before k's place
                                let places = list.places();
                                let upto = places.iter().position(|x| *x == e).unwrap_or(0);
                                let live = places
                                    .iter()
                                    .take(upto + 1)
                                    .rev()
                                    .find(|x| {
                                        Some(**x) != moving
                                            && list.existence_of(**x) == Some(Existence::Live)
                                    })
                                    .copied();
                                (live.and_then(|x| list.winner(x, Facet::Position)), true)
                            } else {
                                (Some(slot), true)
                            }
                        } else {
                            (list.slots.prev_before(slot)?, false)
                        }
                    }
                })
            };
            let (lop, anchored) = match op {
                ListOp::Insert { key, at, value } => {
                    if list.key_known(key) {
                        return Err(refuse(code::KEY_REUSED));
                    }
                    let (left, _) = left_for(at, None)?;
                    let (left, right, side) = list.slots.placement(left)?;
                    (
                        LOp::Insert {
                            key: key.clone(),
                            left,
                            right,
                            side,
                            value: value.clone(),
                        },
                        false,
                    )
                }
                ListOp::Move { key, to } => {
                    let e = elem_of(key)?;
                    let (left, anchored) = left_for(to, Some(e))?;
                    let (left, right, side) = list.slots.placement(left)?;
                    (
                        LOp::Move {
                            elem: e,
                            left,
                            right,
                            side,
                        },
                        anchored,
                    )
                }
                ListOp::Set { key, value } => (
                    LOp::Set {
                        elem: elem_of(key)?,
                        value: value.clone(),
                    },
                    false,
                ),
                ListOp::Delete { key } => (
                    LOp::Delete {
                        elem: elem_of(key)?,
                    },
                    false,
                ),
                ListOp::Restore { key } => {
                    let e = elem_of(key)?;
                    let cover = uncovered(e);
                    if cover.len() > MAX_UNDEL_COVER {
                        return Err(refuse(code::UNDEL_COVER_TOO_LARGE));
                    }
                    (
                        LOp::Undel {
                            elem: e,
                            cover: cover.into_boxed_slice(),
                        },
                        false,
                    )
                }
                ListOp::RestoreCovering { key, covers } => {
                    // live: a no-op, as `ListOp::Restore`
                    let e = elem_of(key)?;
                    let mut cover: Vec<RawId> = covers.iter().map(|c| raw(*c)).collect();
                    cover.sort_unstable();
                    cover.dedup();
                    if cover.iter().any(|d| !list.has_delete(e, *d)) {
                        return Err(refuse(code::RESTORE_COVER_MISMATCH));
                    }
                    let open = uncovered(e);
                    cover.retain(|d| open.binary_search(d).is_ok());
                    if cover.len() > MAX_UNDEL_COVER {
                        return Err(refuse(code::UNDEL_COVER_TOO_LARGE));
                    }
                    (
                        LOp::Undel {
                            elem: e,
                            cover: cover.into_boxed_slice(),
                        },
                        false,
                    )
                }
                ListOp::Drop { key } => {
                    let e = elem_of(key)?;
                    if list.existence_of(e) == Some(Existence::Live) {
                        return Err(refuse(code::DROP_LIVE));
                    }
                    (LOp::Drop { elem: e }, false)
                }
            };
            // A no-op is not a write.
            // Judged on the state the edit's earlier ops left;
            // every refusal above, and the hook below, still applies to the op as asked.
            let noop = match &lop {
                LOp::Delete { elem } => list.existence_of(*elem) == Some(Existence::Hidden),
                LOp::Undel { elem, .. } => list.existence_of(*elem) == Some(Existence::Live),
                _ => false,
            };
            // the host's hook, on the op and its causal past (everything held)
            if let Some(h) = &self.config.hook {
                let me = EventId {
                    agent,
                    seq: Seq::new(*seq),
                };
                let past = SPast {
                    author: agent,
                    event: me,
                    origin: OpOrigin::Local,
                };
                match &lop {
                    LOp::Insert { key, value, .. } => h.check(
                        oi,
                        OpView::ListInsert {
                            root: root_name,
                            key,
                            value,
                        },
                        &past,
                    )?,
                    LOp::Set { elem, value } => {
                        let key = list.elem(*elem).map(|x| x.key.clone()).ok_or(bug("elem"))?;
                        h.check(
                            oi,
                            OpView::ListSet {
                                root: root_name,
                                key: &key,
                                value,
                            },
                            &past,
                        )?
                    }
                    LOp::Drop { elem } => {
                        let key = list.elem(*elem).map(|x| x.key.clone()).ok_or(bug("elem"))?;
                        h.check(
                            oi,
                            OpView::ListDrop {
                                root: root_name,
                                key: &key,
                            },
                            &past,
                        )?
                    }
                    _ => h.check(oi, OpView::Other { root: root_name }, &past)?,
                }
            }
            if noop {
                continue;
            }
            let s = take(seq, 1)?;
            let id = RawId::new(a, s);
            let restores = wstamps.get(&(ei, oi)).copied();
            segs.push((s, seg_of(root32, &lop, anchored, restores)?));
            let l = self
                .structs
                .list_mut(root)
                .ok_or(bug("a list root's state"))?;
            let applied = phase!(
                StructListApply,
                l.apply(
                    id,
                    (lamport_at(s), a),
                    &lop,
                    restores.map(raw),
                    &mut crate::lists::PlaceWalk::default()
                )?
            );
            t.push_list(root, applied);
        }
        Ok(())
    }

    /// The local map ops of edit `ei` (see [`Doc::edit_list`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn edit_map(
        &mut self,
        agent: AgentId,
        ei: usize,
        root_name: &str,
        ops: &[MapOp],
        wstamps: &BTreeMap<(usize, usize), EventId>,
        seq: &mut u64,
        lamport_at: &dyn Fn(u64) -> u64,
        take: &dyn Fn(&mut u64, u64) -> R<u64>,
        segs: &mut Vec<(u64, Segment)>,
        t: &mut Touched,
    ) -> R<()> {
        let root = self.texts.index(root_name).ok_or_else(|| Refusal::NoRoot {
            root: root_name.to_owned(),
        })?;
        if self.texts.kinds.get(root) != Some(&RootKind::Map) {
            return Err(Refusal::WrongKind {
                root: root_name.to_owned(),
            });
        }
        let root32 = u32::try_from(root).map_err(|_| bug("root index"))?;
        for (oi, op) in ops.iter().enumerate() {
            // (key written, value, new nested root, the nested root it is inside)
            let m = self.structs.map(root).ok_or(bug("a map root's state"))?;
            let (key, value, new_root, nested) = match op {
                MapOp::Set { key, value } => (key, Some(value.clone()), false, None),
                MapOp::Delete { key } => (key, None, false, None),
                MapOp::NewRoot { key } => (key, None, true, None),
                MapOp::InRoot { key, inner, value } => {
                    if !map_key_ok(key) {
                        return Err(op_refusal(root_name, oi, code::BAD_KEY));
                    }
                    // the root its writer sees at the key now
                    let target = m
                        .root_at(key)
                        .ok_or_else(|| op_refusal(root_name, oi, code::UNKNOWN_KEY))?;
                    (inner, value.clone(), false, Some(target))
                }
            };
            if !map_key_ok(key) {
                return Err(op_refusal(root_name, oi, code::BAD_KEY));
            }
            let live = match nested {
                Some(n) => m.nested_map(n).is_some_and(|x| x.live(key)),
                None => m.live(key),
            };
            if value.is_none() && !new_root && nested.is_some() && !live {
                return Err(op_refusal(root_name, oi, code::UNKNOWN_KEY));
            }
            let noop = value.is_none() && !new_root && nested.is_none() && !live;
            if let Some(h) = &self.config.hook {
                let me = EventId {
                    agent,
                    seq: Seq::new(*seq),
                };
                let past = SPast {
                    author: agent,
                    event: me,
                    origin: OpOrigin::Local,
                };
                match &value {
                    Some(v) => h.check(
                        oi,
                        OpView::MapSet {
                            root: root_name,
                            key,
                            value: v,
                        },
                        &past,
                    )?,
                    None => h.check(oi, OpView::Other { root: root_name }, &past)?,
                }
            }
            if noop {
                continue;
            }
            let s = take(seq, 1)?;
            let id = RawId::new(agent.get(), s);
            let restores = wstamps.get(&(ei, oi)).copied();
            segs.push((
                s,
                Segment::map(
                    MapWrite::new(root32, key.clone(), value.as_ref().map(to_content))
                        .with_restores(restores)
                        .with_new_root(new_root)
                        .with_nested(nested.map(eid).transpose()?),
                ),
            ));
            let m = self
                .structs
                .map_mut(root)
                .ok_or(bug("a map root's state"))?;
            let st = (lamport_at(s), agent.get());
            let applied = match nested {
                _ if new_root => m.apply_root(id, st, key, restores.map(raw))?,
                Some(n) => m.apply_nested(id, st, n, key, value, restores.map(raw))?,
                None => m.apply(id, st, key, value, restores.map(raw))?,
            };
            t.push_map(root, applied);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// reads

impl Reads<'_> {
    fn list_root(&self, root: &str) -> R<&crate::lists::ListRoot> {
        let i = self.texts.index(root).ok_or_else(|| Refusal::NoRoot {
            root: root.to_owned(),
        })?;
        self.structs.list(i).ok_or_else(|| Refusal::WrongKind {
            root: root.to_owned(),
        })
    }

    fn map_root(&self, root: &str) -> R<&crate::lists::MapRoot> {
        let i = self.texts.index(root).ok_or_else(|| Refusal::NoRoot {
            root: root.to_owned(),
        })?;
        self.structs.map(i).ok_or_else(|| Refusal::WrongKind {
            root: root.to_owned(),
        })
    }

    fn sroot(&self, root: &str) -> R<&SRoot> {
        let i = self.texts.index(root).ok_or_else(|| Refusal::NoRoot {
            root: root.to_owned(),
        })?;
        self.structs
            .roots
            .get(&i)
            .ok_or_else(|| Refusal::WrongKind {
                root: root.to_owned(),
            })
    }

    fn pairs(&self, l: &crate::lists::ListRoot, ids: Vec<RawId>) -> R<Vec<(Key, Value)>> {
        ids.into_iter()
            .map(|e| {
                l.elem(e)
                    .map(|x| (x.key.clone(), x.value().clone()))
                    .ok_or(bug("elem"))
            })
            .collect()
    }

    pub(super) fn s_list(&self, root: &str) -> R<Vec<(Key, Value)>> {
        let l = self.list_root(root)?;
        self.pairs(l, l.visible())
    }

    pub(super) fn s_elem(&self, root: &str, key: &Key) -> R<ElemState> {
        Ok(self.list_root(root)?.state(key))
    }

    pub(super) fn s_elem_id(&self, root: &str, key: &Key) -> R<Option<EventId>> {
        self.list_root(root)?.resolve(key).map(eid).transpose()
    }

    pub(super) fn s_elem_value(&self, root: &str, key: &Key) -> R<Option<Value>> {
        let l = self.list_root(root)?;
        let Some(e) = l.resolve(key) else {
            return Ok(None);
        };
        if l.existence_of(e) == Some(Existence::Dropped) {
            return Ok(None);
        }
        Ok(l.elem(e).map(|x| x.value().clone()))
    }

    pub(super) fn s_hidden(&self, root: &str) -> R<Vec<(Key, Value)>> {
        let l = self.list_root(root)?;
        let mut v = self.pairs(l, l.hidden())?;
        v.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(v)
    }

    pub(super) fn s_places(&self, root: &str) -> R<Vec<Key>> {
        let l = self.list_root(root)?;
        Ok(self
            .pairs(l, l.places())?
            .into_iter()
            .map(|(k, _)| k)
            .collect())
    }

    pub(super) fn s_left_chain(&self, root: &str, key: &Key) -> R<LeftChain> {
        let l = self.list_root(root)?;
        Ok(l.resolve(key).map(|e| l.left_chain(e)).unwrap_or_default())
    }

    pub(super) fn s_shadowed(&self, root: &str) -> R<Vec<(Key, EventId)>> {
        self.list_root(root)?
            .shadowed()
            .into_iter()
            .map(|(k, e)| Ok((k, eid(e)?)))
            .collect()
    }

    pub(super) fn s_map(&self, root: &str) -> R<Vec<(String, Value)>> {
        Ok(self.map_root(root)?.entries())
    }

    pub(super) fn s_map_get(&self, root: &str, key: &str) -> R<Option<Value>> {
        Ok(self.map_root(root)?.get(key).cloned())
    }

    pub(super) fn s_map_roots(&self, root: &str) -> R<Vec<(String, EventId)>> {
        self.map_root(root)?
            .roots()
            .into_iter()
            .map(|(k, id)| Ok((k, eid(id)?)))
            .collect()
    }

    pub(super) fn s_nested_map(&self, root: &str, key: &str) -> R<Option<Vec<(String, Value)>>> {
        let m = self.map_root(root)?;
        Ok(m.root_at(key)
            .and_then(|n| m.nested_map(n))
            .map(|x| x.entries()))
    }

    pub(super) fn s_winner(
        &self,
        root: &str,
        key: &str,
        facet: Facet,
        resolved: bool,
    ) -> R<Option<EventId>> {
        match self.sroot(root)? {
            SRoot::List(l) => {
                let Some(k) = Key::new(key) else {
                    return Ok(None);
                };
                let Some(e) = l.resolve(&k) else {
                    return Ok(None);
                };
                let w = if resolved {
                    l.winner_resolved(e, facet)
                } else {
                    l.winner(e, facet)
                };
                w.map(eid).transpose()
            }
            SRoot::Map(m) => {
                if facet != Facet::Value {
                    return Ok(None);
                }
                let w = if resolved {
                    m.winner_resolved(key)
                } else {
                    m.winner(key)
                };
                w.map(eid).transpose()
            }
        }
    }

    pub(super) fn s_deletes_of(&self, root: &str, key: &Key) -> R<Vec<EventId>> {
        let l = self.list_root(root)?;
        let Some(e) = l.resolve(key) else {
            return Ok(Vec::new());
        };
        l.deletes_of(e).into_iter().map(eid).collect()
    }

    pub(super) fn s_covering_undels(&self, root: &str, key: &Key) -> R<Vec<EventId>> {
        let l = self.list_root(root)?;
        let Some(e) = l.resolve(key) else {
            return Ok(Vec::new());
        };
        l.covering_undels(e).into_iter().map(eid).collect()
    }
}

impl Touched {
    /// One entry per op, in apply order; consecutive ops on one root form one `Applied`
    /// (local and merged alike, so the two streams are equal: the frozen rule).
    pub(super) fn push_list(&mut self, root: usize, a: ListApplied) {
        // a load's quiet sink records no hunks
        if self.quiet {
            return;
        }
        if let Some((r, _, Ops::List(v))) = self.sgroups.last_mut() {
            if *r == root {
                v.push(a);
                return;
            }
        }
        self.sgroups
            .push((root, self.order.len(), Ops::List(vec![a])));
    }

    pub(super) fn push_map(&mut self, root: usize, a: MapApplied) {
        // a load's quiet sink records no hunks
        if self.quiet {
            return;
        }
        if let Some((r, _, Ops::Map(v))) = self.sgroups.last_mut() {
            if *r == root {
                v.push(a);
                return;
            }
        }
        self.sgroups
            .push((root, self.order.len(), Ops::Map(vec![a])));
    }
}
