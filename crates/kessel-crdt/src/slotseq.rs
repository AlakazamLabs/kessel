//! A list root's slot order (tombstones included) and which slots are shown, on the
//! persistent B+tree (`cmap.rs`), as the rope keeps its leaf sequence: every token has a u64
//! **order label** (the order is the labels' order), the sequence is a [`SumMap`] from label to
//! token with a (slots, shown, tokens) count per subtree, and a [`ChunkMap`] finds a slot's
//! labels.
//!
//! **The sequence is the FugueMax tree's Euler tour**.
//! A slot's tour is its open token ([`Tok::Open`]), its left children's tours in sibling order,
//! its slot token ([`Tok::Slot`]), its right children's tours in sibling order and its close
//! token ([`Tok::Close`]); the tree root has no tokens (its tour is the whole sequence).
//! **The open and close tokens are lazy**: a slot has its open token only once it has a left
//! child and its close token only once it has a right child (without them its subtree starts,
//! or ends, at its slot token), so a row appended at the end costs one slot token and its
//! parent's close token. Only slot tokens count as slots, so **the projection of the tour on
//! slot tokens is the list order** and every index query below is a query on the list. A
//! subtree is a contiguous range: its first slot is the slot at index `prefix(open)`, its last
//! the slot at `prefix(close) − 1`, and a new slot goes in at one place (right after a
//! sibling's subtree or its parent's slot token, right before a sibling's subtree or its
//! parent's slot token), so a placement is O(log n) with no walk down the tree.
//!
//! - A slot's index, its visible index and the slot at a visible index are one walk down
//!   (`prefix`, `seek`); the slots next to one are a step or two of an iterator, else a walk
//!   down; an insert or a shown bit flip writes O(1) root-to-leaf paths. O(log n) each, no Vec
//!   of the whole order anywhere.
//! - **Copy on write, O(1) to clone** (the rollback point of an edit, a snapshot, the staged
//!   apply): the first write after a clone copies only the paths it touches.
//! - Labels: new tokens take labels in the gap at their place; a new slot and its parent's new
//!   close (open) token leave the room between them, where the next append after (insert before)
//!   the new slot goes, at most [`LABEL_STEP`] from the fixed neighbours. When the gap is too small, the neighbourhood is relabelled (order
//!   maintenance, after Bender, Cole, Demaine, Farach-Colton and Zito 2002, as `rope.rs`):
//!   amortised O(log n) tokens moved per insert. The order never changes, only labels, which
//!   are local (two replicas with one state may hold different labels) and never in canonical
//!   bytes. Nothing is ever removed.

use crate::cmap::{ChunkMap, Measure, SumMap};
use crate::graph::RawId;

/// The most room a token placed beside a fixed neighbour leaves.
const LABEL_STEP: u128 = 1 << 32;

/// No label: the top of the label space is never given out, so it marks a token a slot doesn't
/// have (only the test-only walk oracle's slots, which have a slot token alone).
const NONE: u64 = u64::MAX;

/// A token of the tour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tok {
    /// Where the slot's subtree starts.
    Open,
    /// The slot itself (the only token that counts in the list).
    Slot,
    /// Where the slot's subtree ends.
    Close,
}

/// One token of the tour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotEnt {
    id: RawId,
    /// The element the slot places (inline: no separate slot → element map to look up or to
    /// write per insert and move); the slot's own ID on its open and close tokens
    elem: RawId,
    shown: bool,
    placed: bool,
    tok: Tok,
}

/// Per subtree: its slots, its shown slots, its placed slots and its tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SlotSum {
    slots: u64,
    shown: u64,
    placed: u64,
    toks: u64,
}

impl Measure<SlotEnt> for SlotSum {
    fn of(e: &SlotEnt) -> Self {
        let slot = e.tok == Tok::Slot;
        SlotSum {
            slots: u64::from(slot),
            shown: u64::from(slot && e.shown),
            placed: u64::from(slot && e.placed),
            toks: 1,
        }
    }
    fn plus(self, o: Self) -> Self {
        SlotSum {
            slots: self.slots + o.slots,
            shown: self.shown + o.shown,
            placed: self.placed + o.placed,
            toks: self.toks + o.toks,
        }
    }
    fn minus(self, o: Self) -> Self {
        // a part of `self`: no field goes below zero
        SlotSum {
            slots: self.slots.saturating_sub(o.slots),
            shown: self.shown.saturating_sub(o.shown),
            placed: self.placed.saturating_sub(o.placed),
            toks: self.toks.saturating_sub(o.toks),
        }
    }
}

/// A slot's labels ([`NONE`]: a token it doesn't have).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Labs {
    open: u64,
    slot: u64,
    close: u64,
}

impl Default for Labs {
    fn default() -> Self {
        Labs {
            open: NONE,
            slot: NONE,
            close: NONE,
        }
    }
}

impl Labs {
    fn of(&self, t: Tok) -> u64 {
        match t {
            Tok::Open => self.open,
            Tok::Slot => self.slot,
            Tok::Close => self.close,
        }
    }

    fn set(&mut self, t: Tok, l: u64) {
        match t {
            Tok::Open => self.open = l,
            Tok::Slot => self.slot = l,
            Tok::Close => self.close = l,
        }
    }
}

/// Where a new slot goes in the tour.
#[derive(Clone, Copy, Debug)]
pub(crate) enum TourAt {
    /// At the start (the tree root's first right child).
    Start,
    /// Right after `x`'s subtree (its close token, or its slot token if it has none).
    AfterSubtree(RawId),
    /// Right before `x`'s subtree (its open token, or its slot token if it has none).
    BeforeSubtree(RawId),
    /// As `p`'s first right child: right after `p`'s slot token.
    FirstRightOf(RawId),
    /// As `p`'s last left child: right before `p`'s slot token.
    LastLeftOf(RawId),
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SlotSeq {
    /// label → token, in order, with the counts
    order: SumMap<u64, SlotEnt, SlotSum>,
    /// slot → its labels
    label: ChunkMap<RawId, Labs>,
}

impl SlotSeq {
    /// Slots held (tokens: one per slot, plus an open and a close token per slot with children).
    pub(crate) fn len(&self) -> usize {
        self.order.sum().slots as usize
    }

    fn tok_label(&self, t: Tok, s: RawId) -> Option<u64> {
        self.label.get(&s).map(|l| l.of(t)).filter(|l| *l != NONE)
    }

    fn label_of(&self, s: RawId) -> Option<u64> {
        self.tok_label(Tok::Slot, s)
    }

    /// The slot at index `i` of the list.
    fn at(&self, i: u64) -> Option<&SlotEnt> {
        self.order.seek(i, |m| m.slots).map(|(_, e, _)| e)
    }

    /// A slot's index in the order.
    pub(crate) fn index_of(&self, s: RawId) -> Option<usize> {
        let l = self.label_of(s)?;
        Some(self.order.prefix(&l).slots as usize)
    }

    /// A shown slot's index among the shown slots (`None`: not shown).
    pub(crate) fn visible_index(&self, s: RawId) -> Option<usize> {
        let l = self.label_of(s)?;
        let (e, before) = self.order.get_with_prefix(&l)?;
        e.shown.then_some(before.shown as usize)
    }

    pub(crate) fn first(&self) -> Option<RawId> {
        self.at(0).map(|e| e.id)
    }

    pub(crate) fn last(&self) -> Option<RawId> {
        self.order
            .sum()
            .slots
            .checked_sub(1)
            .and_then(|i| self.at(i))
            .map(|e| e.id)
    }

    /// The slot token after label `l`: the next few tokens, else a walk down by the counts (a
    /// run of close tokens can follow a slot).
    fn slot_after(&self, l: u64) -> Option<&SlotEnt> {
        let mut it = l.checked_add(1).map(|n| self.order.range_from(&n));
        for _ in 0..4 {
            match it.as_mut().and_then(|i| i.next()) {
                Some((_, e)) if e.tok == Tok::Slot => return Some(e),
                Some(_) => {}
                None => return None,
            }
        }
        self.at(self.order.prefix(&l).slots
            + u64::from(self.order.get(&l).is_some_and(|e| e.tok == Tok::Slot)))
    }

    /// The slot token before label `l` (as [`SlotSeq::slot_after`]).
    fn slot_before(&self, l: u64) -> Option<&SlotEnt> {
        let mut k = l;
        for _ in 0..4 {
            match k.checked_sub(1).and_then(|p| self.order.floor(&p)) {
                Some((_, e)) if e.tok == Tok::Slot => return Some(e),
                Some((p, _)) => k = p,
                None => return None,
            }
        }
        self.order
            .prefix(&l)
            .slots
            .checked_sub(1)
            .and_then(|i| self.at(i))
    }

    /// The slot after `s`.
    pub(crate) fn next(&self, s: RawId) -> Option<Option<RawId>> {
        let l = self.label_of(s)?;
        Some(self.slot_after(l).map(|e| e.id))
    }

    /// The slot before `s`.
    pub(crate) fn prev(&self, s: RawId) -> Option<Option<RawId>> {
        let l = self.label_of(s)?;
        Some(self.slot_before(l).map(|e| e.id))
    }

    /// The element slot `s` places.
    pub(crate) fn elem_of(&self, s: RawId) -> Option<RawId> {
        let l = self.label_of(s)?;
        self.order.get(&l).map(|e| e.elem)
    }

    /// The slot tokens, in order.
    fn slot_ents(&self) -> impl Iterator<Item = &SlotEnt> + '_ {
        self.order
            .iter()
            .map(|(_, e)| e)
            .filter(|e| e.tok == Tok::Slot)
    }

    /// The elements of the shown slots, in order.
    pub(crate) fn shown_elems(&self) -> impl Iterator<Item = RawId> + '_ {
        self.slot_ents().filter(|e| e.shown).map(|e| e.elem)
    }

    /// Every slot in order with the element it places.
    pub(crate) fn iter_with_elem(&self) -> impl Iterator<Item = (RawId, RawId)> + '_ {
        self.slot_ents().map(|e| (e.id, e.elem))
    }

    /// The label of the token `x`'s subtree ends with: its close token, else its slot token.
    fn end_label(&self, x: RawId) -> Option<u64> {
        self.tok_label(Tok::Close, x).or_else(|| self.label_of(x))
    }

    /// The label of the token `x`'s subtree starts with: its open token, else its slot token.
    fn start_label(&self, x: RawId) -> Option<u64> {
        self.tok_label(Tok::Open, x).or_else(|| self.label_of(x))
    }

    /// Insert slot `s` (placing `elem`) at `at` in the tour (a new slot has no children, so it
    /// is its slot token alone). A parent's first right child brings the parent's close token
    /// (right after the new slot), its first left child the parent's open token (right before
    /// it): the two go in together. `None` if `s` is held or `at`'s slot isn't.
    pub(crate) fn insert_tour(&mut self, at: TourAt, s: RawId, elem: RawId) -> Option<()> {
        self.insert_with(at, s, elem, true)
    }

    fn insert_with(&mut self, at: TourAt, s: RawId, elem: RawId, tokens: bool) -> Option<()> {
        if self.label.contains_key(&s) {
            return None;
        }
        let extra = match at {
            TourAt::FirstRightOf(p)
                if tokens
                    && !self.planted_no_lazy_close()
                    && self.tok_label(Tok::Close, p).is_none() =>
            {
                Some((Tok::Close, p))
            }
            TourAt::LastLeftOf(p) if tokens && self.tok_label(Tok::Open, p).is_none() => {
                Some((Tok::Open, p))
            }
            _ => None,
        };
        let labs = self.place(at, if extra.is_some() { 2 } else { 1 })?;
        let (slot, tok) = match extra {
            None => (labs[0], None),
            Some((Tok::Open, p)) => (labs[1], Some((Tok::Open, p, labs[0]))),
            Some((t, p)) => (labs[0], Some((t, p, labs[1]))),
        };
        if let Some((t, p, l)) = tok {
            self.order.insert(
                l,
                SlotEnt {
                    id: p,
                    elem: p,
                    shown: false,
                    placed: false,
                    tok: t,
                },
            );
            self.label.get_mut(&p)?.set(t, l);
        }
        self.order.insert(
            slot,
            SlotEnt {
                id: s,
                elem,
                shown: false,
                placed: false,
                tok: Tok::Slot,
            },
        );
        self.label.insert(
            s,
            Labs {
                slot,
                ..Labs::default()
            },
        );
        Some(())
    }

    fn planted_no_lazy_close(&self) -> bool {
        false
    }

    /// The labels of the gap's neighbours at `at` (`None`: none on that side).
    fn bounds(&self, at: TourAt) -> Option<(Option<u64>, Option<u64>)> {
        let next = |l: u64| {
            l.checked_add(1)
                .and_then(|n| self.order.range_from(&n).next())
                .map(|(k, _)| *k)
        };
        let prev = |l: u64| {
            l.checked_sub(1)
                .and_then(|p| self.order.floor(&p))
                .map(|(k, _)| k)
        };
        Some(match at {
            TourAt::Start => (None, self.order.iter().next().map(|(k, _)| *k)),
            TourAt::AfterSubtree(x) => {
                let l = self.end_label(x)?;
                (Some(l), next(l))
            }
            TourAt::BeforeSubtree(x) => {
                let l = self.start_label(x)?;
                (prev(l), Some(l))
            }
            TourAt::FirstRightOf(p) => {
                let l = self.label_of(p)?;
                (Some(l), next(l))
            }
            TourAt::LastLeftOf(p) => {
                let l = self.label_of(p)?;
                (prev(l), Some(l))
            }
        })
    }

    /// `k` (1 or 2) increasing free labels in the gap at `at` (the first `k` of the result),
    /// relabelling its neighbourhood first if it has fewer.
    fn place(&mut self, at: TourAt, k: u32) -> Option<[u64; 2]> {
        span!(StructSlotPlace);
        for _ in 0..3 {
            let (lo, hi) = self.bounds(at)?;
            // the free labels: [lo_e, hi_e), never NONE
            let lo_e = lo.map_or(0u128, |x| u128::from(x) + 1);
            let hi_e = hi.map_or(u128::from(NONE), u128::from);
            if hi_e >= lo_e + u128::from(k) {
                let room = hi_e - lo_e;
                let picks = if k == 1 {
                    let pick = match (lo, hi) {
                        (None, None) => 1u128 << 63,
                        // next to the upper neighbour: at most a step below it
                        (None, Some(_)) => hi_e - 1 - (room / 2).min(LABEL_STEP - 1).min(room - 1),
                        // next to the lower neighbour: at most a step above it (appends)
                        (Some(_), None) => lo_e + (room / 2).min(LABEL_STEP - 1).min(room - 1),
                        (Some(_), Some(_)) => lo_e + room / 2,
                    };
                    [pick, pick]
                } else if room < 4 {
                    [lo_e + room / 3, lo_e + 2 * room / 3]
                } else {
                    // a new slot with its parent's new close token (a first right child: the
                    // next append, its own first right child, goes between the two) or its
                    // parent's new open token (a first left child: the next insert before it
                    // goes between the two): the room is left between them
                    let d = (room / 8).clamp(1, LABEL_STEP);
                    [lo_e + d, hi_e - d]
                };
                let mut out = [NONE; 2];
                for (o, p) in out.iter_mut().zip(picks) {
                    *o = u64::try_from(p).ok()?;
                }
                return Some(out);
            }
            self.relabel(lo.or(hi)?, k)?;
        }
        None
    }

    /// Spread the labels around `at` evenly (as `rope.rs`'s relabel) to make room for `k` new
    /// tokens: the smallest aligned range of 2^b labels holding `at` that is sparse enough (with
    /// `k` tokens more, at most (4/3)^b of them and at most 1/(2k + 2) of the range) gets its
    /// tokens placed half a step into each one's share, so every token in it has at least `k`
    /// free labels on each side. Amortised O(log n) tokens moved per insert.
    fn relabel(&mut self, at: u64, k: u32) -> Option<()> {
        span!(StructRelabel);
        let mut limit: u128 = 1 << 64;
        let spread = 2 * u128::from(k) + 2;
        for b in 1..=64u32 {
            limit = limit * 4 / 3;
            let size = 1u128 << b;
            let lo = u128::from(at) & !(size - 1);
            let hi = lo + size;
            let below = |x: u128| -> u64 {
                match u64::try_from(x) {
                    Ok(x) => self.order.prefix(&x).toks,
                    Err(_) => self.order.sum().toks,
                }
            };
            let held = u128::from(below(hi).saturating_sub(below(lo)));
            let need = held + u128::from(k);
            if size < spread * need || (b < 64 && need > limit >> 64) {
                continue;
            }
            let step = size / need;
            // the last token's new label stays below NONE
            if lo + step * held.saturating_sub(1) + step / 2 >= u128::from(NONE) {
                continue;
            }
            let start = u64::try_from(lo).ok()?;
            let moved: Vec<(u64, SlotEnt)> = self
                .order
                .range_from(&start)
                .take_while(|(l, _)| u128::from(**l) < hi)
                .map(|(l, e)| (*l, *e))
                .collect();
            for (l, _) in &moved {
                self.order.remove(l);
            }
            for (i, (_, e)) in moved.into_iter().enumerate() {
                span!(StructRelabelMoved);
                let new = u64::try_from(lo + step * i as u128 + step / 2).ok()?;
                self.order.insert(new, e);
                self.label.get_mut(&e.id)?.set(e.tok, new);
            }
            return Some(());
        }
        None
    }

    /// Turn a slot's shown bit on or off.
    pub(crate) fn set_shown(&mut self, s: RawId, on: bool) {
        let Some(l) = self.label_of(s) else { return };
        self.order.update(&l, |e| e.shown = on);
    }

    /// Turn a slot's placed bit on or off.
    pub(crate) fn set_placed(&mut self, s: RawId, on: bool) {
        let Some(l) = self.label_of(s) else { return };
        self.order.update(&l, |e| e.placed = on);
    }

    /// The placed slot at placed index `c` (0-based, in list order) with the element it places:
    /// one seek on the placed count, O(log n).
    pub(crate) fn nth_placed(&self, c: u64) -> Option<(RawId, RawId)> {
        self.order
            .seek(c, |m| m.placed)
            .map(|(_, e, _)| (e.id, e.elem))
    }

    /// The nearest placed slot before `s` with the element it places (`None` inside: there is
    /// none; `None` outside: `s` isn't held): the placed count before `s`'s slot token, then a
    /// seek, O(log n) whatever the slots between.
    pub(crate) fn prev_placed(&self, s: RawId) -> Option<Option<(RawId, RawId)>> {
        let l = self.label_of(s)?;
        let c = self.order.prefix(&l).placed;
        Some(c.checked_sub(1).and_then(|i| self.nth_placed(i)))
    }

    /// The path digest's slot order (`engine_observable.rs`): every slot in list order
    /// (tombstones included) with its element and shown bit, label-free. The labels and the
    /// tour's open and close tokens are set aside (local, and derived from the tree).
    #[cfg(fuzzing)]
    pub(crate) fn observe(&self) -> Vec<(RawId, RawId, bool)> {
        classified!(
            self,
            SlotSeq {
                read: [order],
                excluded: [label,]
            }
        );
        let mut out = Vec::with_capacity(self.len());
        for (_, e) in self.order.iter() {
            classified!(
                e,
                SlotEnt {
                    read: [id, elem, shown, tok],
                    excluded: [placed]
                }
            );
            if e.tok == Tok::Slot {
                out.push((e.id, e.elem, e.shown));
            }
        }
        out
    }

    /// `cut_state_digest`'s slot order (every build; `engine_cut_digest.rs`): what
    /// `SlotSeq::observe` reads, handed to `f` slot by slot in list order, nothing collected.
    pub(crate) fn for_each_slot<E>(
        &self,
        mut f: impl FnMut(RawId, RawId, bool) -> Result<(), E>,
    ) -> Result<(), E> {
        // the guard written out (`digest_fields!`'s form, lib.rs): read is `order`; every other
        // field is set aside by name
        let SlotSeq { order: _, label: _ } = self;
        for (_, e) in self.order.iter() {
            digest_fields!(
                e,
                SlotEnt {
                    read: [id, elem, shown, tok],
                    excluded: [placed]
                }
            );
            if e.tok == Tok::Slot {
                f(e.id, e.elem, e.shown)?;
            }
        }
        Ok(())
    }

    /// Heap bytes (the two trees' exact counters).
    pub(crate) fn heap_bytes(&self) -> u64 {
        (self.order.heap_bytes() + self.label.heap_bytes()) as u64
    }
}

/// A slot order built whole from its tour in order (a checkpoint's load): token k
/// (from 1) of t takes label `k × step`, with `step = min(LABEL_STEP, ⌊(2^64 − 1) / (t + 1)⌋)`,
/// an even spread with room on both sides of every token. O(t log t).
pub(crate) struct TourBuilder {
    out: SlotSeq,
    step: u128,
    k: u128,
}

impl TourBuilder {
    /// A builder for a tour of `tokens` tokens.
    pub(crate) fn new(tokens: usize) -> TourBuilder {
        let step = LABEL_STEP.min(u128::from(NONE) / (tokens as u128 + 1));
        TourBuilder {
            out: SlotSeq::default(),
            step,
            k: 0,
        }
    }

    /// The tour's slots to come, ascending by ID: the label tree is filled in its own order, so
    /// its leaves come out full.
    pub(crate) fn slots(&mut self, ids: impl Iterator<Item = RawId>) {
        for s in ids {
            self.out.label.insert(s, Labs::default());
        }
    }

    /// The next token of the tour: `s`'s `tok` (a slot token places `elem` and is shown or
    /// not, placed or not). `None` if `s` has that token already, or past the declared count.
    pub(crate) fn push(
        &mut self,
        tok: Tok,
        s: RawId,
        elem: RawId,
        shown: bool,
        placed: bool,
    ) -> Option<()> {
        self.k += 1;
        let lab = u64::try_from(self.k * self.step)
            .ok()
            .filter(|l| *l != NONE)?;
        let labs = self.out.label.entry_or_default(s);
        if labs.of(tok) != NONE {
            return None;
        }
        labs.set(tok, lab);
        let (elem, shown, placed) = if tok == Tok::Slot {
            (elem, shown, placed)
        } else {
            (s, false, false)
        };
        self.out.order.insert(
            lab,
            SlotEnt {
                id: s,
                elem,
                shown,
                placed,
                tok,
            },
        );
        Some(())
    }

    pub(crate) fn finish(self) -> SlotSeq {
        self.out
    }
}
