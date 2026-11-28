//! Causal queries: is an event in the past of a set (`in_past`, `happened_before`), and the
//! changes one closure has that another lacks.
//!
//! Both walk changes, not events, and both prune by lamport: an event's ancestors all have a
//! smaller lamport, so a walk looking for `t` never descends below `lamport(t)`.
//! And an agent's events are causally ordered (admission checks it), so `(a, x)` is in the
//! past of `(a, s)` exactly when `x ≤ s`: a walk that reaches any event of `t`'s agent at or
//! after `t` has found `t`.
//!
//! The queries run on a [`View`]: the graph alone, or the graph plus the runs of an update
//! being checked (already ordered and checked up to the one being looked at).

use std::collections::{BTreeMap, BTreeSet};

use super::{DecodedRun, Graph, RawId};

/// [`View::lamport_held`]'s answer: the lamport if readable, and whether the graph holds the event.
pub(crate) type LamportHeld = (Option<u64>, bool);

/// A change as the walks see it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChangeView<'a> {
    pub(crate) agent: u64,
    pub(crate) start: u64,
    pub(crate) len: u64,
    /// The first event's lamport; `None` when it can't be read: an event of a compacted prefix
    /// below the prefix's kept changes (`compact::RECENT`).
    pub(crate) lamport: Option<u64>,
    pub(crate) parents: &'a [RawId],
}

impl ChangeView<'_> {
    /// The lamport of `seq` in this change, if it can be read ([`ChangeView::lamport`]).
    pub(crate) fn lamport_at(&self, seq: u64) -> Option<u64> {
        self.lamport
            .map(|l| l.saturating_add(seq.saturating_sub(self.start)))
    }
}

/// The narrow pass: up to 16 sets in a `u32` beside IN_F (p-one-pass-walk-r0). A pass of at most
/// this many sets takes the narrow mask; the per-run S check's width is [`ONE_PASS_SETS_WIDE`].
pub(crate) const ONE_PASS_SETS: usize = 16;

pub(crate) const ONE_PASS_SETS_WIDE: usize = 64;

/// The per-run S check's sets per pass: [`ONE_PASS_SETS_WIDE`], unless a test build selects the
/// narrow [`ONE_PASS_SETS`] (never shipped).
pub(crate) fn pass_width() -> usize {
    ONE_PASS_SETS_WIDE
}

/// A one-pass flag: IN_F plus one bit per set, as `u32` (up to 16 sets beside IN_F) or `u128`
/// (up to 64).
pub(crate) trait PassMask:
    Copy
    + Eq
    + std::ops::BitOr<Output = Self>
    + std::ops::BitAnd<Output = Self>
    + std::ops::Not<Output = Self>
    + std::ops::BitOrAssign
{
    /// No bit.
    const ZERO: Self;
    /// f's flag.
    const IN_F: Self;
    /// The sets it holds.
    const SETS: usize;
    /// Set `i`'s bit.
    fn bit(i: usize) -> Self;
}

impl PassMask for u32 {
    const ZERO: u32 = 0;
    const IN_F: u32 = 1;
    const SETS: usize = ONE_PASS_SETS;
    fn bit(i: usize) -> u32 {
        1u32 << (i + 1)
    }
}

impl PassMask for u128 {
    const ZERO: u128 = 0;
    const IN_F: u128 = 1;
    const SETS: usize = ONE_PASS_SETS_WIDE;
    fn bit(i: usize) -> u128 {
        1u128 << (i + 1)
    }
}

/// How [`View::sets_hold_s`] ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SetsWalk {
    /// It finished: per set, whether its closure holds S; and the pops.
    Done { holds: Vec<bool>, pops: u64 },
    /// It stopped at its budget after `pops` pops.
    OverBudget { pops: u64 },
}

/// How a metered walk ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Walk {
    /// It finished: the changes in F's closure and not in B's, `(agent, start)`, sorted, and
    /// the queue items it popped.
    Done { crossed: Vec<(u64, u64)>, pops: u64 },
    /// It passed its budget after `pops` pops and stopped.
    OverBudget { pops: u64 },
    /// A walk floored at S ([`View::only_in_above`]) found that `b`'s closure lacks some of
    /// S's maximal events (so `b` doesn't contain S): `crossed` are the changes above S that it
    /// lacks, `uncovered` the other changes holding a maximal event of S that it lacks (≥ 0: a
    /// change partly in S may be in `crossed` already). `crossed.len() + uncovered` is a lower
    /// bound of the changes `b` lacks.
    BaseLacksStable {
        crossed: Vec<(u64, u64)>,
        uncovered: u64,
        pops: u64,
    },
    /// The walk guard W: the walk popped `at`, an event of a
    /// compacted prefix lacking `b`'s flag (and not below an event of its agent popped with it),
    /// so `at` is not in the base's known closure: the closure of `b` through the held graph,
    /// where a compacted event is a leaf. There is no graph below `at` to count, so the walk
    /// stops instead of counting `at`'s one-event "change" as crossed. Exact when no path from
    /// `b` to `at` lies inside compacted history (a compacted event is a leaf here, so such a
    /// path is invisible); otherwise conservative: the caller refuses, the host resyncs from
    /// state. **A sound second guard, never relied on alone**: with
    /// the floor planted off it refused 13 honest peers in 300 seeds whose base held the event
    /// through compacted history; with the floor on (BelowStable for a relay
    /// or peer, BaseTooOld for a client) it fired 0 times on every honest row.
    CrossesCompacted { at: (u64, u64), pops: u64 },
}

/// What one run's past holds, as [`Head::take`] found it from the run's parents alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RunPast {
    /// Every event of the graph (the state before the update) is in the past of the run's
    /// first event.
    pub(crate) covers_graph: bool,
    /// Every event of the graph and of every run taken before it is in the past of the run's
    /// first event: it was built at the head of all of them (one replica's consecutive changes).
    pub(crate) at_head: bool,
}

/// The cheap, exact cases of "is `t` in this run's past" over an update's runs taken in a
/// causal order (admission's agent-line check, step 7, and the text layer's causal-past check,
/// E199). Both walk the parents otherwise, and over a long update of consecutive changes that
/// walk would cross every earlier run, past the text check's cap (E960).
///
/// **Why it is exact.** `S` is the graph's events plus those of the runs taken so far; it is
/// down-closed (every parent is in the graph or an earlier run: the order is causal), so it is
/// the closure of its frontier `F`, its maximal events. A run whose parents include `F` has all
/// of `S` in its past ([`RunPast::at_head`]). Conversely each event of `F` in a new run's past is
/// one of its parents: an ancestor of a parent isn't maximal. So taking the run makes the new
/// frontier `F` without the parents, plus the run's last event (its own events chain). At most
/// one event of `F` is on each agent's line (an agent's events are causally ordered, E195), so
/// fewer parents than `F` can't include it: that test is O(1).
///
/// [`RunPast::covers_graph`]: the graph is the closure of its own frontier, so a run's past holds
/// it when each of the graph's frontier events is a parent or below a parent on its agent's line,
/// or when a parent is an event of an earlier run whose past holds it (the event's past holds
/// its run's parents). A catch-up of changes that were all made after this state is one run
/// after another, whoever made them and in whatever interleaving.
///
/// Both are sufficient conditions only (a run they miss is left to the walk), and a check
/// asks them only where the walk would answer `true`, so no answer changes; only a walk that
/// would have passed its cap now answers.
///
/// Building one is O(1), and a run's tests are
/// O(|parents| · log), where the copy cost O(|G|) per `Head` (twice a load record).
#[derive(Debug, Default)]
pub(crate) struct Head {
    /// The graph frontier's events the runs taken so far took off the frontier.
    removed: BTreeSet<RawId>,
    /// The frontier's events outside the graph's frontier: the runs' last events no later run
    /// named.
    added: BTreeSet<RawId>,
    /// Debug builds: the graph's change count when built (the graph must not change meanwhile).
    #[cfg(debug_assertions)]
    changes: u64,
    /// The runs taken so far, by `(agent, start)`: their end and whether their past holds the
    /// graph.
    taken: BTreeMap<(u64, u64), (u64, bool)>,
    /// The runs taken so far that are not pure-line (their first event's only parent is not
    /// the agent's previous event), by `(agent, start)`: the update's half of the agent-line
    /// jump ([`Head::line_jump`]; the graph's half is `AgentLog::ext`).
    ext: BTreeSet<(u64, u64)>,
}

impl Head {
    /// Before the first run: the graph's frontier (nothing copied).
    pub(crate) fn new(graph: &Graph) -> Head {
        #[cfg(not(debug_assertions))]
        let _ = graph;
        Head {
            removed: BTreeSet::new(),
            added: BTreeSet::new(),
            #[cfg(debug_assertions)]
            changes: graph.changes,
            taken: BTreeMap::new(),
            ext: BTreeSet::new(),
        }
    }

    /// Whether `id` is on the frontier of the graph plus the runs taken so far.
    fn on_frontier(&self, graph: &Graph, id: &RawId) -> bool {
        if graph.frontier.contains(id) {
            !self.removed.contains(id)
        } else {
            self.added.contains(id)
        }
    }

    /// The taken run holding `id`: its graph flag.
    fn taken_run(&self, id: RawId) -> Option<bool> {
        let (&(a, s), &(end, covers)) = self.taken.range(..=(id.agent, id.seq)).next_back()?;
        (a == id.agent && id.seq >= s && id.seq < end).then_some(covers)
    }

    /// Whether `id` is an event of the graph or of a run taken so far.
    pub(crate) fn known(&self, graph: &Graph, id: RawId) -> bool {
        graph.has(id) || self.taken_run(id).is_some()
    }

    /// Take the next run of the causal order: `agent`'s events `start .. end` with `parents`
    /// (sorted, as admission checks them). Returns what its past holds.
    pub(crate) fn take(
        &mut self,
        graph: &Graph,
        agent: u64,
        start: u64,
        end: u64,
        parents: &[RawId],
    ) -> RunPast {
        #[cfg(debug_assertions)]
        debug_assert_eq!(
            graph.changes, self.changes,
            "the graph changed under a Head"
        );
        let g = &graph.frontier;
        // the frontier's size, and it is ⊆ parents iff that many distinct parents are on it
        let len = g.len().saturating_sub(self.removed.len()) + self.added.len();
        let at_head = len <= parents.len() && {
            let mut on = 0usize;
            let mut last = None;
            for p in parents {
                if last != Some(p) && self.on_frontier(graph, p) {
                    on += 1;
                }
                last = Some(p);
            }
            on == len
        };
        // the graph's frontier event on an agent's line is in the past of any later event there
        let graph_direct = g.len() <= parents.len()
            && g.iter()
                .all(|f| parents.iter().any(|p| p.agent == f.agent && p.seq >= f.seq));
        let covers_graph = at_head
            || graph_direct
            || parents
                .iter()
                .any(|p| !graph.has(*p) && self.taken_run(*p) == Some(true));
        for p in parents {
            if g.contains(p) {
                self.removed.insert(*p);
            } else {
                self.added.remove(p);
            }
        }
        if end > start {
            let top = RawId::new(agent, end - 1);
            if g.contains(&top) {
                self.removed.remove(&top);
            } else {
                self.added.insert(top);
            }
        }
        self.taken.insert((agent, start), (end, covers_graph));
        if !(start > 0 && parents == [RawId::new(agent, start - 1)]) {
            self.ext.insert((agent, start));
        }
        RunPast {
            covers_graph,
            at_head,
        }
    }

    /// The agent-line jump for a walk looking for an event of another agent than `c`'s
    /// (`c` in the graph or a run taken so far): `None` unless `c` is pure-line (its first
    /// event's only parent is its agent's previous event); then the last event of the agent's
    /// nearest change below `c` that isn't pure-line. The changes between are pure-line too, so
    /// the past of any event of `c` holds no event of another agent that the target's past
    /// lacks: the walk may go there instead of to `c`'s parent, with the same answer, in
    /// O(log) instead of one step per change. (As the d walk's jump, `View::walk`.)
    pub(crate) fn line_jump(&self, graph: &Graph, c: &ChangeView<'_>) -> Option<RawId> {
        let a = c.agent;
        if !(c.start > 0 && c.parents == [RawId::new(a, c.start - 1)]) {
            return None;
        }
        let skip = false;
        let top = |start: u64, end: u64| -> Option<RawId> {
            if skip {
                start.checked_sub(1).map(|s| RawId::new(a, s))
            } else {
                end.checked_sub(1).map(|s| RawId::new(a, s))
            }
        };
        if let Some(&(_, s)) = self.ext.range((a, 0)..(a, c.start)).next_back() {
            let &(end, _) = self.taken.get(&(a, s))?;
            return top(s, end);
        }
        let log = graph.agents.get(&a)?;
        let i = log.ext.partition_point(|s| *s < c.start);
        let s = *log.ext.get(i.checked_sub(1)?)?;
        top(s, log.entry_at(s)?.end())
    }
}

/// The graph, optionally with pending (checked, not yet applied) runs on top.
pub(crate) struct View<'a> {
    pub(crate) graph: &'a Graph,
    /// Pending runs by `(agent, start)`.
    pub(crate) pending: BTreeMap<(u64, u64), &'a DecodedRun>,
    pops: std::cell::Cell<u64>,
}

impl<'a> View<'a> {
    /// One raw pop of a walk through this view.
    pub(crate) fn add_pop(&self) {
        self.pops.set(self.pops.get().saturating_add(1));
    }

    /// The raw pops so far, and reset them.
    pub(crate) fn take_pops(&self) -> u64 {
        self.pops.replace(0)
    }

    pub(crate) fn of(graph: &'a Graph) -> View<'a> {
        View {
            graph,
            pending: BTreeMap::new(),
            pops: std::cell::Cell::new(0),
        }
    }

    /// The change holding `id`.
    pub(crate) fn change_of(&self, id: RawId) -> Option<ChangeView<'a>> {
        if let Some(e) = self.graph.entry_of(id) {
            return Some(ChangeView {
                agent: id.agent,
                start: e.start,
                len: e.len,
                lamport: Some(e.lamport),
                parents: &e.parents,
            });
        }
        // An event of a compacted prefix is a leaf of every walk (it has no entry, and
        // no walk needs below it: everything there is in S, which is causally closed). Its
        // lamport is read for the prefix's kept changes (`compact::RECENT`) and is `None` below
        // them: every lamport reader returns `None` there, never a stand-in 0. A floored walk
        // drops a deep event at push, unread (S's interior; `View::walk`)
        if let Some(l) = self
            .graph
            .agents
            .get(&id.agent)
            .filter(|l| l.compacted(id.seq))
        {
            return Some(ChangeView {
                agent: id.agent,
                start: id.seq,
                len: 1,
                lamport: l.prefix().lamport_of(id.seq),
                parents: &[],
            });
        }
        // a tiered agent's event: a compacted leaf the same, its top's lamport alone read
        if self
            .graph
            .floor
            .get(&id.agent)
            .is_some_and(|f| id.seq < f.next)
        {
            return Some(ChangeView {
                agent: id.agent,
                start: id.seq,
                len: 1,
                lamport: self.graph.lamport_of(id),
                parents: &[],
            });
        }
        let (_, r) = self.pending.range(..=(id.agent, id.seq)).next_back()?;
        (r.agent == id.agent && id.seq >= r.start && id.seq < r.end()).then_some(ChangeView {
            agent: r.agent,
            start: r.start,
            len: r.len,
            lamport: Some(r.lamport),
            parents: &r.parents,
        })
    }

    /// `id`'s lamport, if it is in the view and can be read. `None` for an event outside the view
    /// and for an event of a compacted prefix below its kept changes, as every lamport reader returns
    /// (`Graph::lamport_of`, [`ChangeView::lamport_at`], [`View::lamport_held`]). A caller that decides on it decides on a read
    /// value only; where it can't, it decides only when the run's own past holds S, else it
    /// refuses, typed.
    pub(crate) fn readable_lamport(&self, id: RawId) -> Option<u64> {
        self.change_of(id).and_then(|c| c.lamport_at(id.seq))
    }

    /// [`View::readable_lamport`].
    pub(crate) fn lamport_of(&self, id: RawId) -> Option<u64> {
        self.readable_lamport(id)
    }

    /// `id`'s lamport, if it can be read ([`View::readable_lamport`]), and whether the graph itself
    /// holds `id` (its entry was the one found), from the same lookup. `None`: `id` is outside the
    /// view; `Some((None, _))`: it is in the view, its lamport unreadable (compacted deep).
    pub(crate) fn lamport_held(&self, id: RawId) -> Option<LamportHeld> {
        if let Some(e) = self.graph.entry_of(id) {
            return Some((Some(e.lamport_at(id.seq)), true));
        }
        self.change_of(id).map(|c| (c.lamport_at(id.seq), false))
    }

    /// Whether the causal closure of `parents` holds the graph's S: its events are the graph's or
    /// the runs pending in this view, closed through their parents and their agent's previous
    /// event; the floored walk from the frontier answers `Done`. `None`: an event outside the view,
    /// or the walk has no answer. The lamport-read assertion: a
    /// decision that skipped an unreadable lamport stands only when the run's own past holds S.
    /// Unmetered: it runs only where such a decision is checked (a load's, or a test build's
    /// cross-check of the door's precondition), never on an honest door's path.
    pub(crate) fn past_holds_s(&self, parents: &[RawId]) -> Option<bool> {
        let g = self.graph;
        if g.stable.is_empty() {
            return Some(true);
        }
        let mut ext: BTreeSet<RawId> = BTreeSet::new();
        let mut seen: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut stack: Vec<RawId> = parents.to_vec();
        while let Some(p) = stack.pop() {
            if g.has(p) {
                ext.insert(p);
                continue;
            }
            let (_, r) = self.pending.range(..=(p.agent, p.seq)).next_back()?;
            if r.agent != p.agent || p.seq >= r.end() {
                return None;
            }
            if seen.insert((r.agent, r.start)) {
                stack.extend_from_slice(&r.parents);
                if r.start > 0 {
                    stack.push(RawId::new(r.agent, r.start - 1));
                }
            }
        }
        let b: Vec<RawId> = ext.into_iter().collect();
        Some(matches!(
            View::of(g).only_in_above(&g.frontier(), &b)?,
            Walk::Done { .. }
        ))
    }

    /// Whether `t` is in the causal closure of `from` (inclusive: `t ∈ from` counts). `None`
    /// if `t` or a walked event is not in the view.
    ///
    /// Callers ask it only while admitting an
    /// update (or through [`Graph::covers_compacted`]), and an update whose base lacks part of
    /// the compacted prefix is refused anyway (`E182` / `E264`, step 9 of `check.rs`).
    pub(crate) fn reaches(&self, t: RawId, from: &[RawId]) -> Option<bool> {
        if self.graph.compacted(t) {
            return Some(true);
        }
        let lt = self.lamport_of(t)?;
        let mut seen: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut stack: Vec<RawId> = from.to_vec();
        while let Some(x) = stack.pop() {
            self.add_pop();
            if x.agent == t.agent {
                // the agent's own line is causal: (a, x) ⊒ (a, t) iff x ≥ t
                if x.seq >= t.seq {
                    return Some(true);
                }
                continue; // its past has only smaller lamports than (a, t)'s: prune
            }
            let c = self.change_of(x)?;
            // every ancestor of x has a lamport below lamport(x) ≤ lamport(t); an x whose lamport
            // can't be read is compacted deep: a leaf, and (the compacted part being causally
            // closed, `t` not in it) it can't reach `t`
            if c.lamport_at(x.seq).is_none_or(|l| l <= lt) {
                continue;
            }
            if seen.insert((c.agent, c.start)) {
                stack.extend_from_slice(c.parents);
            }
        }
        Some(false)
    }

    /// The changes in the closure of `f` that are not in the closure of `b`, as
    /// `(agent, change start)`, sorted. `b`'s events must be in the view.
    ///
    /// The walk keeps a queue of events ordered by `(lamport, agent, seq)`, each flagged with
    /// the closures it is known to be in, and pops the greatest. Every path into an event
    /// comes from a greater lamport, so an event's flags are final when it is popped. It
    /// stops once every queued event is in both closures. Also returns how many queue items
    /// it popped: the walk's own cost.
    ///
    /// **Metered.** After each pop, `over(pops, crossed)` is asked whether
    /// the walk has passed its budget, given the changes crossed so far; if it has, the walk
    /// stops and returns [`Walk::OverBudget`]. This is the walk used while no stability
    /// frontier bounds it (and for a relay whose base doesn't contain S).
    pub(crate) fn only_in(
        &self,
        f: &[RawId],
        b: &[RawId],
        over: &dyn Fn(u64, u64) -> bool,
    ) -> Option<Walk> {
        self.walk(f, b, false, over, self.jumps(), self.settles(), &mut None)
    }

    /// Whether an event of S is settled at push (always, but under the reference mutant
    /// `PopsStable`, which queues and pops them). See
    /// [`View::walk`].
    fn settles(&self) -> bool {
        true
    }

    /// Whether the agent-line jump is on (always, but under the reference mutant `NoJump`).
    fn jumps(&self) -> bool {
        true
    }

    /// [`View::only_in`] floored at the stability frontier S: it never
    /// descends below S, so it costs O(changes above S), whatever the history below.
    ///
    /// **Same result.** When `b`'s closure contains S, the changes `f` has and `b` lacks all
    /// lie above S, and every path into an event above S runs through events above S (S is
    /// down-closed), so the flags of every event above S are exact without walking S: the
    /// result equals [`View::only_in`]'s.
    ///
    /// **When `b` lacks part of S** ([`Walk::BaseLacksStable`]). Take a maximal event s of S
    /// outside closure(`b`) (one exists if any event of S is outside it). Every descendant of s
    /// is outside closure(`b`) too, so no event of S descends from s: s is one of S's maximal
    /// events. So either s is a member of `f` (a seed), or a path from `f` reaches s through
    /// events above S that are in `f`'s closure only: the walk pops all of those and so queues
    /// s with `f`'s flag, and s never gets `b`'s. Conversely, every path from `b` into a maximal
    /// event of S runs through events above S, so such an event's flags are exact when it is
    /// popped. The walk therefore keeps S's maximal events that it queued with `f`'s flag open
    /// until they get `b`'s flag or are popped without it (then `b` lacks them). An event of S
    /// that is not maximal is never a witness: it may be in closure(`b`) through paths inside S.
    pub(crate) fn only_in_above(&self, f: &[RawId], b: &[RawId]) -> Option<Walk> {
        self.walk(
            f,
            b,
            true,
            &|_, _| false,
            self.jumps(),
            self.settles(),
            &mut None,
        )
    }

    /// [`View::only_in_above`] metered: after each pop `over(pops, crossed)` is asked, as in
    /// [`View::only_in`], and past it the walk stops with [`Walk::OverBudget`].
    pub(crate) fn only_in_above_metered(
        &self,
        f: &[RawId],
        b: &[RawId],
        over: &dyn Fn(u64, u64) -> bool,
    ) -> Option<Walk> {
        self.walk(f, b, true, over, self.jumps(), self.settles(), &mut None)
    }

    /// - an event is open while it lacks IN_F or any set's bit; an S-maximal one while it has IN_F
    ///   and lacks a set's bit;
    /// - an S-maximal event settled (or popped) with IN_F and without set i's bit is set i's
    ///   witness: its closure lacks S;
    /// - the agent-line inheritance is kept per bit; the jump fires only on a full flag (IN_F and
    ///   every bit; the accepted cost caveat: it may pop more than the most of the single walks,
    ///   never past their sum).
    ///
    /// For each set the answer is `only_in_above(f, set)`'s (`Walk::Done` or not). `over(pops)` is
    /// asked after every pop: past it the pass stops, `SetsWalk::OverBudget`. `None`: an event
    /// outside the view, or a jump below S (the caller's typed Invariant). With S empty every set
    /// holds it (no walk).
    pub(crate) fn sets_hold_s(
        &self,
        f: &[RawId],
        sets: &[Vec<RawId>],
        over: &dyn Fn(u64) -> bool,
    ) -> Option<SetsWalk> {
        if sets.len() <= ONE_PASS_SETS {
            self.sets_hold_s_w::<u32>(f, sets, over)
        } else {
            self.sets_hold_s_w::<u128>(f, sets, over)
        }
    }

    /// [`View::sets_hold_s`] at mask `M`'s width.
    fn sets_hold_s_w<M: PassMask>(
        &self,
        f: &[RawId],
        sets: &[Vec<RawId>],
        over: &dyn Fn(u64) -> bool,
    ) -> Option<SetsWalk> {
        let in_f = M::IN_F;
        if sets.len() > M::SETS {
            return None;
        }
        let g = self.graph;
        if g.stable.is_empty() {
            return Some(SetsWalk::Done {
                holds: vec![true; sets.len()],
                pops: 0,
            });
        }
        let bit = |i: usize| -> M { M::bit(i) };
        let all: M = (0..sets.len()).fold(M::ZERO, |m, i| m | bit(i));
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum At {
            Above,
            Frontier,
            Interior,
        }
        let is_open = |flag: M, at: At| -> bool {
            match at {
                At::Above => flag & in_f == M::ZERO || flag & all != all,
                At::Frontier => flag & in_f != M::ZERO && flag & all != all,
                At::Interior => false,
            }
        };
        let at = |id: RawId| {
            if !g.in_stable(id) {
                At::Above
            } else if g.stable.contains(&id) {
                At::Frontier
            } else {
                At::Interior
            }
        };
        let planted = |_: ()| false;
        let (drops_seed_bit, inherits_bit0) = (planted(()), planted(()));
        // the queue by (lamport, agent, seq) with each event's flag; the queued events' lamports by id
        type ByLamport<T> = BTreeMap<(u64, u64, u64), T>;
        type ById = BTreeMap<(u64, u64), u64>;
        let mut by_lamport: ByLamport<M> = BTreeMap::new();
        let mut by_id: ById = BTreeMap::new();
        let mut s_max: ByLamport<M> = BTreeMap::new();
        let mut open = 0usize;
        let mut lacking: M = M::ZERO;
        // push `id` with `flag`: S's interior dropped unread, S's maximal events kept beside the queue
        let push = |id: RawId,
                    flag: M,
                    by_lamport: &mut ByLamport<M>,
                    by_id: &mut ById,
                    s_max: &mut ByLamport<M>,
                    open: &mut usize|
         -> Option<()> {
            let a = at(id);
            if a == At::Interior {
                return Some(());
            }
            debug_assert!(
                !(g.compacted(id) && a == At::Above),
                "a compacted event above S in the one pass: ({}, {})",
                id.agent,
                id.seq
            );
            let l = self.readable_lamport(id)?;
            let slot = if a == At::Frontier {
                s_max.entry((l, id.agent, id.seq)).or_insert(M::ZERO)
            } else {
                by_lamport.entry((l, id.agent, id.seq)).or_insert(M::ZERO)
            };
            let was = *slot != M::ZERO && is_open(*slot, a);
            *slot |= flag;
            match (was, is_open(*slot, a)) {
                (false, true) => *open += 1,
                (true, false) => *open -= 1,
                _ => {}
            }
            if a == At::Above {
                by_id.insert((id.agent, id.seq), l);
            }
            Some(())
        };
        let seeding = phase_guard!(PrSeed);
        for id in f {
            push(
                *id,
                in_f,
                &mut by_lamport,
                &mut by_id,
                &mut s_max,
                &mut open,
            )?;
        }
        for (i, set) in sets.iter().enumerate() {
            let b = if drops_seed_bit && i == 0 {
                M::ZERO
            } else {
                bit(i)
            };
            for id in set {
                push(*id, b, &mut by_lamport, &mut by_id, &mut s_max, &mut open)?;
            }
        }
        drop(seeding);
        let _looping = phase_guard!(PrLoop);
        // per agent, per bit: the highest seq popped with that bit, + 1 (0: none)
        let mut seen: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut pops = 0u64;
        #[cfg(debug_assertions)]
        let mut last_lamport = u64::MAX;
        while open > 0 {
            while let Some((&k, _)) = s_max.last_key_value() {
                if open == 0 || by_lamport.last_key_value().is_some_and(|(t, _)| *t > k) {
                    break;
                }
                let (_, fl) = s_max.pop_last()?;
                count!(CountPrSettles, 1);
                if is_open(fl, At::Frontier) {
                    open -= 1;
                }
                if fl & in_f != M::ZERO {
                    lacking |= all & !fl;
                }
            }
            if open == 0 {
                break;
            }
            let ((lam, agent, seq), flag) = by_lamport.pop_last()?;
            #[cfg(debug_assertions)]
            {
                assert!(lam <= last_lamport, "the one pass popped out of lamport order: ({agent}, {seq}) at {lam} after {last_lamport}");
                last_lamport = lam;
            }
            #[cfg(not(debug_assertions))]
            let _ = lam;
            pops += 1;
            count!(CountPrPops, 1);
            if over(pops) {
                return Some(SetsWalk::OverBudget { pops });
            }
            by_id.remove(&(agent, seq));
            let id = RawId::new(agent, seq);
            if is_open(flag, At::Above) {
                open -= 1;
            }
            let c = self.change_of(id)?;
            let mark = g.stable_mark(agent);
            let low = c.start.max(mark);
            let lower = by_id
                .range((agent, low)..(agent, seq))
                .next_back()
                .map(|(k, _)| *k);
            let full = flag & in_f != M::ZERO && flag & all == all;
            let jump_to = if self.jumps() && lower.is_none() {
                self.jump_target(id, &c, if full { 3 } else { 0 }, mark, true, &by_id)?
            } else {
                None
            };
            // the per-bit agent-line record
            let bits = flag & all;
            if bits != M::ZERO {
                let rec = seen.entry(agent).or_insert_with(|| vec![0; sets.len()]);
                for (i, r) in rec.iter_mut().enumerate().take(sets.len()) {
                    if bits & bit(i) != M::ZERO {
                        *r = (*r).max(seq + 1);
                    }
                }
            }
            let mut targets: Vec<RawId> = Vec::new();
            match (lower, jump_to) {
                (Some((a, s)), _) => targets.push(RawId::new(a, s)),
                (None, Some(t)) => targets.push(t),
                (None, None) if low > c.start => targets.push(RawId::new(agent, low - 1)),
                (None, None) => targets.extend_from_slice(c.parents),
            }
            for t in targets {
                let mut fl = flag;
                if let Some(rec) = seen.get(&t.agent) {
                    for (i, r) in rec.iter().enumerate().take(sets.len()) {
                        let from = if inherits_bit0 {
                            rec.first().copied().unwrap_or(0)
                        } else {
                            *r
                        };
                        if from > t.seq + 1 {
                            fl |= bit(i);
                        }
                    }
                }
                push(t, fl, &mut by_lamport, &mut by_id, &mut s_max, &mut open)?;
            }
        }
        Some(SetsWalk::Done {
            holds: (0..sets.len())
                .map(|i| lacking & bit(i) == M::ZERO)
                .collect(),
            pops,
        })
    }

    /// The walk. **The agent-line jump** (`jump`): an event above S popped
    /// with both flags, whose change is pure-line (its first event's only parent is its agent's
    /// previous event) and has no queued event below it in the change, hands its flags not to
    /// that parent but to the highest of: the nearest queued event of its agent below the
    /// change; the last event of its agent's nearest change below that is not pure-line
    /// (`AgentLog::ext`, binary search); and, floored, S's top event on that line. Every event
    /// skipped is an ancestor of the popped one, so it is in both closures, and popping it would
    /// only pass both flags down a chain that references no other agent. A skipped event queued
    /// later by another child still takes b's flag from the agent-line inheritance (`seen_b`), so
    /// it is never counted as crossed; f's flag is never needed for it (every caller's `f` is the
    /// frontier, and every event is in closure(f)). An f-only chain is never jumped: its changes
    /// are crossed. So the jump changes the cost, never the answer. Its own cost is one range
    /// query and one binary search, O(log), inside the pop it belongs to (charged as that pop).
    /// It never lands below S: asserted (the walk returns `None`, the caller's `Invariant`).
    ///
    /// **S's events are settled at push, never queued** (`settle`). A
    /// floored walk never descends from an event of S; of S it needs only whether b's closure lacks one
    /// of S's maximal events. So an event of S that isn't maximal is dropped where it is pushed: it is
    /// never open, never descended, and its flags reach nothing above S (the agent-line inheritance
    /// from it could reach only its own agent's lower events, all in S and none maximal, as it is
    /// above them). A maximal event of S is kept beside the queue with its flags; they are final once
    /// every queued event is below it (every child has a greater lamport), and it is settled there, as
    /// the walk before popped it: open while it has f's flag alone, then lacking or not. The events
    /// popped above S, their order, the crossed set and the witnesses are those of the walk that queued
    /// S's events (the equivalence property test, `frontier_pt.rs`); only S's pops are gone (P_3 = 0). Each costs
    /// one map operation inside the pop that pushed it, as any push does.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        f: &[RawId],
        b: &[RawId],
        floored: bool,
        over: &dyn Fn(u64, u64) -> bool,
        jump: bool,
        settle: bool,
        rec: &mut Option<BTreeMap<(u64, u64), u8>>,
    ) -> Option<Walk> {
        const IN_F: u8 = 1;
        const IN_B: u8 = 2;
        const BOTH: u8 = IN_F | IN_B;
        /// Where an event sits against S. Only S's maximal events can witness that `b` lacks
        /// part of S: an event of S that has a descendant in S may be in closure(`b`) through
        /// paths inside S, which a floored walk doesn't follow.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum At {
            Above,
            Frontier,
            Interior,
        }
        // open: an event above S lacking a flag; a maximal event of S with f's flag and not b's
        fn is_open(flag: u8, at: At) -> bool {
            match at {
                At::Above => flag != BOTH,
                At::Frontier => flag == IN_F,
                At::Interior => false,
            }
        }
        struct Q {
            by_lamport: BTreeMap<(u64, u64, u64), u8>,
            by_id: BTreeMap<(u64, u64), u64>,
            open: usize,
            /// S's events settled at push; the maximal ones pushed so far, with their flags
            settle: bool,
            s_max: BTreeMap<(u64, u64, u64), u8>,
            /// planted (test builds, `SettleFrontierAtPush`): a maximal event of S dropped at push too
            drop_max: bool,
        }
        impl Q {
            fn push(&mut self, l: u64, id: RawId, flag: u8, at: At) {
                if self.settle && at != At::Above {
                    if at == At::Interior || self.drop_max {
                        return;
                    }
                    let slot = self.s_max.entry((l, id.agent, id.seq)).or_insert(0);
                    let was = *slot != 0 && is_open(*slot, at);
                    *slot |= flag;
                    match (was, is_open(*slot, at)) {
                        (false, true) => self.open += 1,
                        (true, false) => self.open -= 1,
                        _ => {}
                    }
                    return;
                }
                let slot = self.by_lamport.entry((l, id.agent, id.seq)).or_insert(0);
                let before = *slot;
                *slot |= flag;
                let after = *slot;
                self.by_id.insert((id.agent, id.seq), l);
                let was = before != 0 && is_open(before, at);
                match (was, is_open(after, at)) {
                    (false, true) => self.open += 1,
                    (true, false) => self.open -= 1,
                    _ => {}
                }
            }
        }
        let at = |id: RawId| {
            if !floored || !self.graph.in_stable(id) {
                At::Above
            } else if self.graph.stable.contains(&id) {
                At::Frontier
            } else {
                At::Interior
            }
        };
        let settle = settle && floored;
        let drop_max = false;
        let mut q = Q {
            by_lamport: BTreeMap::new(),
            by_id: BTreeMap::new(),
            open: 0,
            settle,
            s_max: BTreeMap::new(),
            drop_max,
        };
        // the walk's key: an event is classified before its
        // lamport is read, and an S-interior event of a floored walk is dropped unread (settled
        // at push): a compacted deep event is always S-interior, so no unreadable lamport
        // ever reaches the queue. Should one (an unsettled walk on a compacted graph: test
        // reference mutants only), the walk answers `None`, the caller's typed Invariant, never a
        // stand-in key
        let key = |id: RawId, at: At| -> Option<Option<u64>> {
            if settle && at == At::Interior {
                return Some(None);
            }
            debug_assert!(
                !(settle && self.graph.compacted(id) && at == At::Above),
                "a compacted event above S in a floored walk: ({}, {})",
                id.agent,
                id.seq
            );
            self.readable_lamport(id).map(Some)
        };
        for (set, flag) in [(f, IN_F), (b, IN_B)] {
            for id in set {
                let a = at(*id);
                if let Some(l) = key(*id, a)? {
                    q.push(l, *id, flag, a);
                }
            }
        }
        // Per agent, the highest seq popped with b's flag. By the agent line, (a, x) has every
        // (a, y < x) in its past, so an event pushed after a later event of its agent popped
        // with b's flag takes it at once. Without this, an event of a change queued only after
        // the change's top popped (by a child of lower lamport) missed the top's flag, and the
        // walk counted a shared change as crossed. (f's flag needs no such rule: every caller's
        // `f` is the graph's frontier, so every event is in closure(f) and reached through it.)
        let mut seen_b: BTreeMap<u64, u64> = BTreeMap::new();
        let no_inherit = false;
        let mut out: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut pops = 0u64;
        // the changes of S's maximal events that b's closure lacks
        let mut lacking: BTreeSet<(u64, u64)> = BTreeSet::new();
        // W is read per pop only on a compacted graph (one comparison per walk otherwise)
        let w_on =
            self.graph.is_compacted() && !plant_off!(self.graph.plants, WalkSkipCompactedCross);
        // the walk pops in non-increasing
        // lamport order, so a change's first pop is its highest popped event; CHECKED on every walk
        // in test and debug builds, so the proof can't drift from the walk
        #[cfg(debug_assertions)]
        let mut last_lamport = u64::MAX;
        while q.open > 0 {
            while let Some((&k, _)) = q.s_max.last_key_value() {
                if q.open == 0 || q.by_lamport.last_key_value().is_some_and(|(t, _)| *t > k) {
                    break;
                }
                let ((_, a, s), fl) = q.s_max.pop_last()?;
                if is_open(fl, At::Frontier) {
                    q.open -= 1;
                }
                if fl == IN_F {
                    lacking.insert((a, self.change_of(RawId::new(a, s))?.start));
                }
                if let Some(r) = rec.as_mut() {
                    r.insert((a, s), fl);
                }
            }
            if q.open == 0 {
                break;
            }
            let ((_lam, agent, seq), flag) = q.by_lamport.pop_last()?;
            #[cfg(debug_assertions)]
            {
                assert!(_lam <= last_lamport, "a walk popped out of lamport order: ({agent}, {seq}) at {_lam} after {last_lamport}");
                last_lamport = _lam;
            }
            pops += 1;
            super::cut::step();
            if over(pops, out.len() as u64) {
                return Some(Walk::OverBudget { pops });
            }
            q.by_id.remove(&(agent, seq));
            if let Some(r) = rec.as_mut() {
                r.insert((agent, seq), flag);
            }
            let id = RawId::new(agent, seq);
            let here = at(id);
            // W: an event of a compacted prefix the base's known closure lacks (its flag is final
            // here: every event handing it a flag has a higher lamport and popped already; the
            // agent-line inheritance counted too)
            if w_on
                && here == At::Above
                && flag & IN_B == 0
                && self.graph.compacted(id)
                && !seen_b.get(&agent).is_some_and(|x| *x > seq)
            {
                return Some(Walk::CrossesCompacted {
                    at: (agent, seq),
                    pops,
                });
            }
            if is_open(flag, here) {
                q.open -= 1;
            }
            let c = self.change_of(id)?;
            let mark = if floored {
                self.graph.stable_mark(agent)
            } else {
                0
            };
            let low = c.start.max(mark);
            let lower = if here == At::Above {
                q.by_id
                    .range((agent, low)..(agent, seq))
                    .next_back()
                    .map(|(k, _)| *k)
            } else {
                None
            };
            let jump_to = if jump && here == At::Above && lower.is_none() {
                self.jump_target(id, &c, flag, mark, floored, &q.by_id)?
            } else {
                None
            };
            let skip_seen_b = false;
            if flag & IN_B != 0 && !skip_seen_b {
                let m = seen_b.entry(agent).or_insert(seq);
                *m = (*m).max(seq);
            }
            if here != At::Above {
                // never descend below S; a maximal event of S popped with f's flag only is one
                // b's closure lacks
                if here == At::Frontier && flag == IN_F {
                    lacking.insert((agent, self.change_of(id)?.start));
                }
                continue;
            }
            if flag == IN_F {
                out.insert((agent, c.start));
            }
            // the nearest queued event below this one in the same change takes over the
            // flag for the rest of the change; otherwise the flag passes to the parents. Floored,
            // a change partly in S hands its flag to its last event in S instead (its parents
            // are in S). With both flags on a pure-line change: the agent-line jump.
            let mut targets: Vec<RawId> = Vec::new();
            match (lower, jump_to) {
                (Some((a, s)), _) => targets.push(RawId::new(a, s)),
                (None, Some(t)) => targets.push(t),
                (None, None) if low > c.start => targets.push(RawId::new(agent, low - 1)),
                (None, None) => targets.extend_from_slice(c.parents),
            }
            for t in targets {
                let inherit = !no_inherit && seen_b.get(&t.agent).is_some_and(|x| *x > t.seq);
                let fl = if inherit { flag | IN_B } else { flag };
                let a = at(t);
                if let Some(l) = key(t, a)? {
                    q.push(l, t, fl, a);
                }
            }
        }
        if floored && !lacking.is_empty() {
            // a change partly in S may be both crossed (above S) and a witness (its part in S)
            let uncovered = lacking.difference(&out).count() as u64;
            return Some(Walk::BaseLacksStable {
                crossed: out.into_iter().collect(),
                uncovered,
                pops,
            });
        }
        Some(Walk::Done {
            crossed: out.into_iter().collect(),
            pops,
        })
    }

    /// The agent-line jump's target for popped event `id` of change `c` with `flag` (see
    /// [`View::walk`]): `Some(Some(t))` to jump to `t`, `Some(None)` when the jump doesn't apply,
    /// `None` when the floor assertion fails (a target below S).
    #[allow(clippy::option_option)]
    fn jump_target(
        &self,
        id: RawId,
        c: &ChangeView<'_>,
        flag: u8,
        mark: u64,
        floored: bool,
        by_id: &BTreeMap<(u64, u64), u64>,
    ) -> Option<Option<RawId>> {
        const BOTH: u8 = 3;
        // outside test builds, nothing is planted
        macro_rules! planted {
            ($m:ident) => {{
                let on = false;
                on
            }};
        }
        let flag_ok = flag == BOTH || (flag == 1 && planted!(JumpOnFOnly));
        let agent = id.agent;
        let pure = c.start > 0
            && c.parents.len() == 1
            && c.parents.first() == Some(&RawId::new(agent, c.start - 1));
        let Some(log) = self.graph.agents.get(&agent) else {
            return Some(None);
        };
        // only a change the graph holds, starting at or above S's mark (a change partly below it
        // is handed to S's top event by the caller)
        if !flag_ok || !pure || c.start < mark || log.entry_at(c.start).is_none() {
            return Some(None);
        }
        // the nearest queued event of the agent below the change, at or above S's mark
        let queued = if planted!(JumpPastQueued) {
            None
        } else {
            by_id
                .range((agent, mark)..(agent, c.start))
                .next_back()
                .map(|(k, _)| k.1)
        };
        // the last event of the nearest change below that is not pure-line
        let i = log.ext.partition_point(|s| *s < c.start);
        let skip = usize::from(planted!(JumpSkipsExternal));
        let ext_last = i
            .checked_sub(1 + skip)
            .and_then(|j| log.ext.get(j))
            .and_then(|s| log.entry_at(*s))
            .map(|e| e.end() - 1);
        let floor = (floored && mark > 0 && !planted!(JumpIgnoresFloor)).then(|| mark - 1);
        let Some(target) = [queued, ext_last, floor].into_iter().flatten().max() else {
            return Some(None);
        };
        // the floor assertion: the jump never lands below S
        if floored && mark > 0 && target < mark - 1 {
            return None;
        }
        Some(Some(RawId::new(agent, target)))
    }
}
