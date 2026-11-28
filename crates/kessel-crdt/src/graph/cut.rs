//! **Why it is exact.** Every change is applied after its parents, so an ancestor's apply
//! position is at most its descendant's, and the closure of a set of held events never holds a
//! change applied after the latest of them. Let `p` be the latest position among the base's
//! changes. The changes applied at `≤ p` are a down-closed set: the closure of their own
//! frontier `F_p`. When the base **is** `F_p` (as a set), closure(base) is exactly those
//! changes, so the crossed changes are exactly the ones applied after `p`: a suffix of the apply
//! order (its length from the per-position change counts, `Graph::pos_index`), and per author a
//! suffix of its line (an author's changes are applied in seq order), found by binary search on
//! the line's positions. With S set, the cut is used only when S lies inside the prefix (every
//! maximal event of S applied at `≤ p`): then closure(base) holds S and the floored walk would
//! finish with the same d.
//!
//! **Deciding that the base is `F_p`** ([`Graph::base_is_prefix_frontier`]), exactly, from the
//! base's own entries: an event is in `F_p` iff it is the last event of its change, that change
//! was applied at `≤ p`, and no change at `≤ p` names it as a parent (`Entry::covered`: the
//! position of the first that does). An interior event never is (the next event of its change
//! follows it, at the same position). So a base (a set: step 9 builds it as one, and the decoder
//! refuses duplicate parents in a run) is `F_p` iff each of its events passes and it has
//! `|F_p|` of them (`Graph::pos_index` keeps the frontier's width per position).
//!
//! **Compacted bases**: a compacted event has no entry, so the test can't be made; the
//! cut is taken only when no base event is compacted ([`Graph::cut_compacted`]), and the walk
//! runs otherwise. `covered` is rebuilt on load from the kept entries alone, which is exact: a
//! child of a kept change is never compacted (S is causally closed and compaction takes whole
//! S-prefixes).
//!
//! **The step model** (the meter's unit, a pop: one ordered-queue operation, O(log)). The cut
//! counts one step per base event looked up (its entry: a binary search) and one per author line
//! visited (its O(1) test and, if it has changes after `p`, its binary search). Reading S's
//! positions is seeding, uncounted on every path (the walk's own seeding reads the base's and
//! the frontier's lamports, uncounted too). The cut runs only when its steps are at most the
//! changes after `p` (= d), each of which the walk pops at least once (a crossed change is popped
//! with f's flag only and never jumped), so it is never metered above the walk. When it doesn't
//! run, nothing of it is metered: the walk is.

use std::collections::BTreeMap;

use super::causal::{View, Walk};
use super::{Graph, RawId};

/// An upper bound of the index's heap per change (for the load estimate): a position's packed
/// change count and frontier width (8 B, at most one position per change, with the radix
/// vector's nodes) and `Entry::covered` (8 B, counted with the entry).
pub(crate) const INDEX_BYTES_PER_CHANGE: u64 = 24;

/// Bits of a packed index word holding the frontier width; the rest hold the change count.
const WIDTH_BITS: u32 = 24;
/// A width too large to keep: the cut is refused at that position.
pub(crate) const WIDTH_MAX: u64 = (1 << WIDTH_BITS) - 1;

/// A position's change count and frontier width in one word (`None`: the count needs more than
/// 40 bits, and the index stops). A width of `WIDTH_MAX` or more is kept as `WIDTH_MAX`.
pub(crate) fn pack(changes: u64, width: u64) -> Option<u64> {
    (changes < 1 << (64 - WIDTH_BITS)).then(|| (changes << WIDTH_BITS) | width.min(WIDTH_MAX))
}

/// [`pack`]'s inverse: the change count, and the width (`None` when too large to have kept).
pub(crate) fn unpack(x: u64) -> (u64, Option<u32>) {
    let w = x & WIDTH_MAX;
    (x >> WIDTH_BITS, (w < WIDTH_MAX).then_some(w as u32))
}

/// One executed step of the cut, or a walk's pop (test builds count it).
pub(crate) fn step() {}

/// The cut's d: the changes after `p`, per author (`(agent, changes)`, sorted), and its metered
/// pops; or past the metering bound after `pops`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Cut {
    Done {
        d: u64,
        per_agent: Vec<(u64, u64)>,
        pops: u64,
    },
    OverBudget {
        pops: u64,
    },
}

/// d by the cut or by the walk, as the check would take it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum D {
    Cut(Cut),
    Walk(Walk),
}

/// Whether the cut may assume the base is `F_p` (test builds: the property test's reference says so).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decide {
    /// Decide with [`Graph::base_is_prefix_frontier`].
    Graph,
}

impl Graph {
    /// The latest apply position among `b`'s changes (`None` if an event isn't held).
    pub(crate) fn latest_position(&self, b: &[RawId]) -> Option<u64> {
        let mut p = 0u64;
        for x in b {
            if self.cut_on_compacted_base_planted() && self.compacted(*x) {
                // planted: a compacted event's position taken as its prefix's latest
                p = p.max(self.agents.get(&x.agent)?.prefix().max_at.get());
                continue;
            }
            p = p.max(self.entry_of(*x)?.at.get());
        }
        Some(p)
    }

    /// The changes applied at positions `≤ p`, and the frontier's width after them. `None` for a
    /// position the index doesn't know (before the one it starts after, or that one), or whose
    /// frontier was too wide to keep.
    pub(crate) fn prefix_counts(&self, p: u64) -> Option<(u64, u32)> {
        if self.pos_from > 0 && p <= self.pos_from {
            return None;
        }
        match p.checked_sub(self.pos_from.saturating_add(1)) {
            None => Some((0, 0)),
            Some(i) => match unpack(*self.pos_index.get(usize::try_from(i).ok()?)?) {
                (n, Some(w)) => Some((n, w)),
                (_, None) => None,
            },
        }
    }

    /// Whether event `e` is in `F_p`, the frontier of the changes at positions `≤ p`
    /// (`None`: it has no entry).
    pub(crate) fn in_prefix_frontier(&self, e: RawId, p: u64) -> Option<bool> {
        if self.cut_on_compacted_base_planted() && self.compacted(e) {
            // planted: a compacted prefix's top taken as maximal at every position
            return Some(
                self.agents
                    .get(&e.agent)
                    .and_then(|l| l.prefix().top(e.agent))
                    == Some(e),
            );
        }
        let c = self.entry_of(e)?;
        Some(
            c.end().checked_sub(1) == Some(e.seq)
                && c.at.get() <= p
                && (c.covered == 0 || c.covered > p),
        )
    }

    /// Whether `b` (strictly ascending, held) is exactly `F_p`.
    pub(crate) fn base_is_prefix_frontier(&self, b: &[RawId], p: u64) -> Option<bool> {
        debug_assert!(
            b.windows(2).all(|w| matches!(w, [x, y] if x < y)),
            "the cut's base is a set, strictly ascending"
        );
        let (_, w) = self.prefix_counts(p)?;
        if b.len() != w as usize {
            return Some(false);
        }
        for e in b {
            step();
            if !self.in_prefix_frontier(*e, p)? {
                return Some(false);
            }
        }
        Some(true)
    }

    /// Start the index afresh after position `at` (a load from a compacted checkpoint at `at`:
    /// the frontiers of earlier prefixes held compacted tops covered since, which the kept
    /// entries can't tell).
    pub(crate) fn restart_cut_index(&mut self, at: u64) {
        let before = self.pos_index.heap_bytes() as u64;
        self.pos_index = crate::cmap::ChunkVec::default();
        self.heap = self.heap.saturating_sub(before);
        self.pos_from = at;
        self.cut_index_ok = true;
    }

    pub(crate) fn cut_compacted(&self, e: RawId) -> bool {
        if self.cut_on_compacted_base_planted() {
            return false;
        }
        self.compacted(e)
    }

    /// Try the cut for base `b` (held events, distinct), floored at S (`floored`, S set) or
    /// metered by `over(pops, crossed)` as the walk is. `None` when it doesn't apply: the index is
    /// off, S isn't inside the prefix, the base isn't (or isn't known to be) `F_p`, or (unless
    /// `ungated`, tests) its steps would pass d.
    pub(crate) fn cut_try(
        &self,
        b: &[RawId],
        floored: bool,
        over: &dyn Fn(u64, u64) -> bool,
        decide: Decide,
        ungated: bool,
    ) -> Option<Cut> {
        self.cut_with(b, floored, over, decide, ungated, true)
    }

    /// [`Graph::cut_try`], and with `per_author` false no per-author counts: d alone, from the
    /// prefix counts, without visiting the agent lines, so its steps are the base's lookups
    /// (a load's replay, ungated, whose debits are meters the
    /// load doesn't credit). `per_agent` is then empty.
    pub(crate) fn cut_with(
        &self,
        b: &[RawId],
        floored: bool,
        over: &dyn Fn(u64, u64) -> bool,
        decide: Decide,
        ungated: bool,
        per_author: bool,
    ) -> Option<Cut> {
        if !self.cut_index_ok {
            return None;
        }
        if b.iter().any(|e| self.cut_compacted(*e)) {
            return None;
        }
        let p = self.latest_position(b)?;
        let ignore_prefix = false;
        if p < self.compacted_max_at && !ignore_prefix {
            return None;
        }
        let ignore_stable = false;
        // planted (tests only, `crate::plant`): this guard alone off
        let ignore_stable = ignore_stable || plant_off!(self.plants, CutSkipStableEntry);
        if floored
            && !ignore_stable
            && !self
                .stable
                .iter()
                .all(|s| self.entry_of(*s).is_some_and(|e| e.at.get() <= p))
        {
            return None;
        }
        // planted (tests only, `crate::plant`): the frontier check alone off
        let skip_fp = plant_off!(self.plants, CutSkipPrefixFrontier);
        let is_fp = match decide {
            Decide::Graph if skip_fp => true,
            Decide::Graph => self.base_is_prefix_frontier(b, p)?,
        };
        if !is_fp {
            return None;
        }
        let (n_p, _) = self.prefix_counts(p)?;
        let d = self.changes.checked_sub(n_p)?;
        let lines = self.agents.len() as u64;
        if (b.len() as u64).saturating_add(lines) > d && !ungated {
            return None;
        }
        // the base's lookups (the test above) are the cut's own steps
        let mut steps = b.len() as u64;
        let mut per: BTreeMap<u64, u64> = BTreeMap::new();
        // the agent lines, for the per-author counts only (none visited without them)
        if per_author {
            bench_count!(CutAgentLines, self.agents.len());
            for (a, log) in self.agents.iter() {
                step();
                steps += 1;
                if log.entries.last().is_some_and(|e| e.at.get() > p) {
                    let i = log.entries.partition_point(|e| e.at.get() <= p);
                    per.insert(*a, (log.entries.len() - i) as u64);
                }
            }
        }
        if !floored && over(steps, d) {
            return Some(Cut::OverBudget { pops: steps });
        }
        Some(Cut::Done {
            d,
            per_agent: per.into_iter().collect(),
            pops: steps,
        })
    }

    /// d for base `b`: the cut when it applies, else the walk from the frontier (floored at S
    /// when `floored`, else metered by `over`), metered as the walk alone.
    pub(crate) fn d_by_cut_or_walk(
        &self,
        b: &[RawId],
        floored: bool,
        over: &dyn Fn(u64, u64) -> bool,
    ) -> Option<D> {
        if let Some(c) = self.cut_try(b, floored, over, Decide::Graph, false) {
            return Some(D::Cut(c));
        }
        let view = View::of(self);
        let f = self.frontier();
        Some(D::Walk(if floored {
            view.only_in_above(&f, b)?
        } else {
            view.only_in(&f, b, over)?
        }))
    }
}

impl Graph {
    /// `Mutant::CutOnCompactedBase`: in test builds through the graph's mutant, and planted on a
    /// document (`crate::plant`, tests only: the probe's plain-build rows).
    #[inline]
    fn cut_on_compacted_base_planted(&self) -> bool {
        plant_off!(self.plants, CutOnCompactedBase)
    }
}
