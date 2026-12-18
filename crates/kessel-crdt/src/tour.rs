//! **A subtree is a contiguous range of the list.** So the tour answers "the last element of this
//! subtree" (`RootText::rightmost`) and "the first" (`leftmost`) in two walks down, however deep
//! the chain. It is **built only when a placement walk passes `RootText::WALK_STEPS`**, once for a
//! document's life in memory, and from then on kept by every integrate and collapse: a document
//! with no long chain pays nothing. The charge is a function of the tree alone (the walk's first
//! steps, then a fixed charge), the same whether a replica's tour exists yet, so E960 for a placement never
//! differs between replicas (for the placement alone: the graph's walks are metered by what they visit).
//!
//! **Nodes are segments of an implicit chain**, not the rope's runs: consecutive elements of which
//! no inner one has an explicit child. A run's inner element can have an explicit right child
//! sorted after the rest of the run, which then stays one run in the list, so its closes don't all
//! fall at one place: the segment splits there, and the chain's next element becomes its right
//! child here. A segment has a self token, an open token once it has a left child and a close token
//! once it has a right child; the tour is open, the left children's tours, self, the right
//! children's tours, close. Parents below C have no tokens: their resident children stand alone in
//! the sequence, each subtree still contiguous, and no query crosses between them.
//!
//! Labels are local (never in canonical bytes), as `rope.rs`'s: order maintenance after Bender,
//! Cole, Demaine, Farach-Colton and Zito. Copy on write, O(1) to clone.

use crate::cmap::{ChunkMap, Measure, SumMap};
use crate::graph::RawId;
use crate::rope::Side;

/// The most room a token placed beside a fixed neighbour leaves.
const LABEL_STEP: u128 = 1 << 32;
/// No token of this kind.
const NONE: u64 = u64::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Open,
    Own,
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Token {
    seg: RawId,
    kind: Kind,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TourSum {
    owns: u64,
    toks: u64,
}

impl Measure<Token> for TourSum {
    fn of(t: &Token) -> Self {
        TourSum {
            owns: u64::from(t.kind == Kind::Own),
            toks: 1,
        }
    }
    fn plus(self, o: Self) -> Self {
        TourSum {
            owns: self.owns + o.owns,
            toks: self.toks + o.toks,
        }
    }
    fn minus(self, o: Self) -> Self {
        TourSum {
            owns: self.owns.saturating_sub(o.owns),
            toks: self.toks.saturating_sub(o.toks),
        }
    }
}

/// A segment: its last seq and its tokens' labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seg {
    last: u64,
    open: u64,
    own: u64,
    close: u64,
}

impl Seg {
    fn start(&self) -> u64 {
        if self.open != NONE {
            self.open
        } else {
            self.own
        }
    }

    fn end(&self) -> u64 {
        if self.close != NONE {
            self.close
        } else {
            self.own
        }
    }

    fn set(&mut self, k: Kind, l: u64) {
        match k {
            Kind::Open => self.open = l,
            Kind::Own => self.own = l,
            Kind::Close => self.close = l,
        }
    }
}

/// A build's next token (`Tour::from_order`): open, self with the segment's last seq, close.
#[derive(Clone, Copy, Debug)]
pub(crate) enum BuildTok {
    Open(RawId),
    Own(RawId, u64),
    Close(RawId),
}

/// Where a new token goes.
#[derive(Clone, Copy, Debug)]
enum Pos {
    After(u64),
    Before(u64),
    End,
}

/// Planted bugs (the tree's property test against the reference model must catch each).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TourPlants {
    /// The subtree's last element read one own token too early.
    pub(crate) off_by_one: bool,
    /// A first right child doesn't bring its parent's close token.
    pub(crate) no_lazy_close: bool,
}

/// One root's tour (module docs).
#[derive(Clone, Debug, Default)]
pub(crate) struct Tour {
    seq: SumMap<u64, Token, TourSum>,
    segs: ChunkMap<RawId, Seg>,
    pub(crate) plants: TourPlants,
    /// 1: what a measurement row counts for a built tour.
    pub(crate) builds: u64,
}

impl Tour {
    /// Heap bytes, O(1).
    pub(crate) fn heap_bytes(&self) -> usize {
        self.seq.heap_bytes() + self.segs.heap_bytes()
    }

    /// Segments held.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.segs.len()
    }

    /// The segment holding `x`.
    fn seg_of(&self, x: RawId) -> Option<(RawId, Seg)> {
        let (k, s) = self.segs.floor(&x)?;
        (k.agent == x.agent && x.seq <= s.last).then_some((k, *s))
    }

    /// Whether `x` has tokens.
    pub(crate) fn holds(&self, x: RawId) -> bool {
        self.seg_of(x).is_some()
    }

    /// The last element of `x`'s subtree (`x` any element of a segment: an inner one's subtree
    /// ends where the segment's does, by the invariant).
    pub(crate) fn subtree_last(&self, x: RawId) -> Option<RawId> {
        let (_, s) = self.seg_of(x)?;
        let mut n = if s.close != NONE {
            self.seq.prefix(&s.close).owns
        } else {
            self.seq.prefix(&s.own).owns + 1
        };
        if self.plants.off_by_one && n >= 2 {
            n -= 1;
        }
        let (_, t, _) = self.seq.seek(n.checked_sub(1)?, |c| c.owns)?;
        let y = self.segs.get(&t.seg)?;
        Some(RawId::new(t.seg.agent, y.last))
    }

    /// The first element of `x`'s subtree (`x` itself when inner to its segment: no left child).
    pub(crate) fn subtree_first(&self, x: RawId) -> Option<RawId> {
        let (k, s) = self.seg_of(x)?;
        if k != x {
            return Some(x);
        }
        let n = self.seq.prefix(&s.start()).owns;
        let (_, t, _) = self.seq.seek(n, |c| c.owns)?;
        Some(t.seg)
    }

    pub(crate) fn from_order(toks: Vec<BuildTok>, plants: TourPlants) -> Option<Tour> {
        let mut seq: Vec<(u64, Token)> = Vec::with_capacity(toks.len());
        let mut by_seg: Vec<(RawId, Kind, u64, u64)> = Vec::with_capacity(toks.len());
        for (i, t) in toks.into_iter().enumerate() {
            let l = u64::try_from((i as u128 + 1) * LABEL_STEP).ok()?;
            let (seg, kind, last) = match t {
                BuildTok::Open(s) => (s, Kind::Open, 0),
                BuildTok::Own(s, last) => (s, Kind::Own, last),
                BuildTok::Close(s) => (s, Kind::Close, 0),
            };
            seq.push((l, Token { seg, kind }));
            by_seg.push((seg, kind, l, last));
        }
        by_seg.sort_unstable_by_key(|x| x.0);
        let mut segs: Vec<(RawId, Seg)> = Vec::with_capacity(by_seg.len());
        for (seg, kind, l, last) in by_seg {
            if segs.last().is_none_or(|x| x.0 != seg) {
                segs.push((
                    seg,
                    Seg {
                        last: seg.seq,
                        open: NONE,
                        own: NONE,
                        close: NONE,
                    },
                ));
            }
            let (_, s) = segs.last_mut()?;
            s.set(kind, l);
            if kind == Kind::Own {
                s.last = last;
            }
        }
        Some(Tour {
            seq: SumMap::from_sorted(seq),
            segs: ChunkMap::from_sorted(segs),
            plants,
            builds: 1,
        })
    }

    /// The labels on either side of `p`, as bounds of the gap.
    fn bounds(&self, p: Pos) -> Option<(u128, u128)> {
        let top = (u128::from(u64::MAX)) - 1;
        let prev = |l: u64| -> Option<u128> {
            match self.seq.prefix(&l).toks.checked_sub(1) {
                Some(i) => self.seq.seek(i, |c| c.toks).map(|(k, _, _)| u128::from(k)),
                None => Some(0),
            }
        };
        let next = |l: u64| -> u128 {
            self.seq
                .range_from(&l)
                .map(|(k, _)| *k)
                .find(|k| *k > l)
                .map_or(top, u128::from)
        };
        Some(match p {
            Pos::After(l) => (u128::from(l), next(l)),
            Pos::Before(l) => (prev(l)?, u128::from(l)),
            Pos::End => {
                let n = self.seq.sum().toks;
                match n.checked_sub(1) {
                    Some(i) => (
                        self.seq
                            .seek(i, |c| c.toks)
                            .map(|(k, _, _)| u128::from(k))?,
                        top,
                    ),
                    None => (0, top),
                }
            }
        })
    }

    /// A new token at `p`. `p`'s label may move (a relabel), so it is named by what it marks.
    fn put(&mut self, p: PosOf, seg: RawId, kind: Kind) -> Option<u64> {
        for _ in 0..2 {
            let pos = self.resolve(p)?;
            let (lo, hi) = self.bounds(pos)?;
            if hi - lo >= 2 {
                let l = u64::try_from(lo + ((hi - lo) / 2).min(LABEL_STEP)).ok()?;
                self.seq.insert(l, Token { seg, kind });
                return Some(l);
            }
            self.relabel(u64::try_from(lo).ok()?)?;
        }
        None
    }

    fn resolve(&self, p: PosOf) -> Option<Pos> {
        let read = |r: RawId, f: fn(&Seg) -> u64| self.segs.get(&r).map(f);
        Some(match p {
            PosOf::AfterEnd(r) => Pos::After(read(r, Seg::end)?),
            PosOf::AfterOwn(r) => Pos::After(read(r, |s| s.own)?),
            PosOf::BeforeStart(r) => Pos::Before(read(r, Seg::start)?),
            PosOf::BeforeOwn(r) => Pos::Before(read(r, |s| s.own)?),
            PosOf::End => Pos::End,
        })
    }

    /// Spread out the labels around `at` (`rope.rs`'s `relabel`, over tokens).
    fn relabel(&mut self, at: u64) -> Option<()> {
        let mut limit: u128 = 1 << 64;
        for k in 1..=64u32 {
            limit = limit * 4 / 3;
            let size = 1u128 << k;
            let lo = u128::from(at) & !(size - 1);
            let hi = lo + size;
            let below = |x: u128| -> u64 {
                u64::try_from(x).map_or(self.seq.sum().toks, |x| self.seq.prefix(&x).toks)
            };
            let need = u128::from(below(hi).saturating_sub(below(lo))) + 1;
            if size < 2 * need || (k < 64 && need > limit >> 64) {
                continue;
            }
            let step = size / need;
            let start = u64::try_from(lo).ok()?;
            let moved: Vec<(u64, Token)> = self
                .seq
                .range_from(&start)
                .take_while(|(l, _)| u128::from(**l) < hi)
                .map(|(l, t)| (*l, *t))
                .collect();
            for (l, _) in &moved {
                self.seq.remove(l);
            }
            for (i, (_, t)) in moved.into_iter().enumerate() {
                let new = u64::try_from(lo + step * (i as u128 + 1)).ok()?;
                self.seq.insert(new, t);
                self.segs.get_mut(&t.seg)?.set(t.kind, new);
            }
            return Some(());
        }
        None
    }

    /// `p` the last element of its segment: what followed it becomes its right child here.
    fn split_after(&mut self, p: RawId) -> Option<()> {
        let (k, s) = self.seg_of(p)?;
        if s.last == p.seq {
            return Some(());
        }
        let q = RawId::new(p.agent, p.seq + 1);
        // the old close token closes the second part
        if s.close != NONE {
            self.seq.update(&s.close, |t| t.seg = q)?;
        }
        self.segs.insert(
            q,
            Seg {
                last: s.last,
                open: NONE,
                own: NONE,
                close: s.close,
            },
        );
        let first = self.segs.get_mut(&k)?;
        first.last = p.seq;
        first.close = NONE;
        let own = self.put(PosOf::AfterOwn(k), q, Kind::Own)?;
        self.segs.get_mut(&q)?.own = own;
        let close = self.put(PosOf::AfterEnd(q), k, Kind::Close)?;
        self.segs.get_mut(&k)?.close = close;
        Some(())
    }

    /// A new node `n ..= last` of the tree: its parent and side, its right siblings around it
    /// (`prev`, `next`: first elements), whether it continues its parent's implicit chain.
    pub(crate) fn add(
        &mut self,
        n: RawId,
        last: u64,
        parent: Option<RawId>,
        side: Side,
        (prev, next): (Option<RawId>, Option<RawId>),
        implicit: bool,
    ) -> Option<()> {
        // the parent the last (right) or first (left) element of a segment, if it has tokens
        let held = parent.filter(|p| self.holds(*p));
        match (held, side) {
            (Some(p), Side::Right) => self.split_after(p)?,
            (Some(p), Side::Left) => {
                let (k, _) = self.seg_of(p)?;
                if k != p {
                    self.split_after(RawId::new(p.agent, p.seq.checked_sub(1)?))?;
                }
            }
            _ => {}
        }
        // a continuation with nothing else on its parent: the same segment, longer
        if let (true, Some(p), None, None) = (implicit, held, prev, next) {
            let (k, s) = self.seg_of(p)?;
            if s.close == NONE {
                self.segs.get_mut(&k)?.last = last;
                return Some(());
            }
        }
        let pos = match side {
            Side::Right => match (
                prev.filter(|x| self.holds(*x)),
                held,
                next.filter(|x| self.holds(*x)),
            ) {
                (Some(x), _, _) => PosOf::AfterEnd(x),
                (None, Some(p), _) => PosOf::AfterOwn(self.seg_of(p)?.0),
                (None, None, Some(x)) => PosOf::BeforeStart(x),
                (None, None, None) => PosOf::End,
            },
            Side::Left => match (next.filter(|x| self.holds(*x)), held) {
                (Some(x), _) => PosOf::BeforeStart(x),
                (None, Some(p)) => PosOf::BeforeOwn(self.seg_of(p)?.0),
                (None, None) => PosOf::End,
            },
        };
        let own = self.put(pos, n, Kind::Own)?;
        self.segs.insert(
            n,
            Seg {
                last,
                open: NONE,
                own,
                close: NONE,
            },
        );
        if let Some(p) = held {
            let (k, s) = self.seg_of(p)?;
            match side {
                Side::Right if s.close == NONE && !self.plants.no_lazy_close => {
                    let c = self.put(PosOf::AfterEnd(n), k, Kind::Close)?;
                    self.segs.get_mut(&k)?.close = c;
                }
                Side::Left if s.open == NONE => {
                    let o = self.put(PosOf::BeforeOwn(n), k, Kind::Open)?;
                    self.segs.get_mut(&k)?.open = o;
                }
                _ => {}
            }
        }
        Some(())
    }

    /// Below the compacted part: seqs `0 .. next` of each agent `(agent, next)` have collapsed, so
    /// their tokens go (a segment straddling `next` splits first). O(segments collapsed × log).
    pub(crate) fn remove_below(&mut self, cs: &[(u64, u64)]) -> Option<()> {
        for &(a, next) in cs {
            let Some(top) = next.checked_sub(1) else {
                continue;
            };
            if self.holds(RawId::new(a, top)) {
                self.split_after(RawId::new(a, top))?;
            }
            let gone: Vec<(RawId, Seg)> = self
                .segs
                .range_from(&RawId::new(a, 0))
                .take_while(|(k, _)| k.agent == a && k.seq < next)
                .map(|(k, s)| (*k, *s))
                .collect();
            for (k, s) in gone {
                for l in [s.open, s.own, s.close] {
                    if l != NONE {
                        self.seq.remove(&l);
                    }
                }
                self.segs.remove(&k);
            }
        }
        Some(())
    }
}

/// A place named by what is there, so a relabel can't stale it.
#[derive(Clone, Copy, Debug)]
enum PosOf {
    AfterEnd(RawId),
    AfterOwn(RawId),
    BeforeStart(RawId),
    BeforeOwn(RawId),
    End,
}
