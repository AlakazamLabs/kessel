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

pub(crate) mod by_set;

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

/// The changes a floored walk's jump on f's flag alone skipped, counted, not listed:
/// in total and per author. Each skipped change is crossed
/// and never popped, so it is in no walk result's `crossed` list when the walk counts
/// ([`View::only_in_above_counted_metered`]): d is `crossed.len() + total`, and an author's
/// count its popped crossed changes plus its entry here. Beside them, the walk's floor
/// (step 9's walk alone): its probe steps and its raises.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Skipped {
    /// Every skipped change.
    pub(crate) total: u64,
    /// Per author: its skipped changes (authors with none absent).
    pub(crate) per_agent: BTreeMap<u64, u64>,
    /// The floor's probe steps: each prefix lookup, each queued or `seen_b`
    /// entry inspected, and the one scan of S. Beside the pops, never in them: the meter (`over`)
    /// is asked with the pops alone; the walk's steps are `pops + probe_steps`.
    pub(crate) probe_steps: u64,
    /// The times the walk raised its floor.
    pub(crate) floor_hits: u64,
}

/// The widest prefix frontier `F_p` the walk's floor checks: past it the probe
/// is skipped in one lookup. Covers a 128-agent swarm on one device.
pub(crate) const MAX_WALK_FLOOR_WIDTH: u32 = 256;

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

/// The per-run S check's pass ([`View::sets_hold_s`]) as its floor reads it.
struct SPass<'q, M> {
    /// The queued events above S, by `(lamport, agent, seq)`, with their flags.
    by_lamport: &'q BTreeMap<(u64, u64, u64), M>,
    /// S's maximal events not settled yet, the same.
    s_max: &'q BTreeMap<(u64, u64, u64), M>,
    /// Per agent and set: the highest seq popped with the set's bit, + 1.
    seen: &'q BTreeMap<u64, Vec<u64>>,
}

/// The test-only bugs of the per-run S check's floor (`Mutant::SFloor*`); none outside test builds.
#[derive(Clone, Copy, Default)]
struct SFloorPlants {
    one_too_high: bool,
}

/// The floor of one pass of the per-run S check ([`View::sets_hold_s`]).
struct SFloor<M> {
    /// The least position asked ([`View::s_floor_min`]).
    min_at: u64,
    /// The positions, at or above `min_at`, of events met with a set's bit, with those bits: asked
    /// when the pass pops an event at or below them.
    waiting: BTreeMap<u64, M>,
    /// The sets asked at each position (once each).
    asked: BTreeMap<u64, M>,
    /// S's maximal events settled so far, with their final flags.
    settled: BTreeMap<RawId, M>,
    /// The sets the floor found holding S.
    resolved: M,
    /// Probe steps: every event and line looked at. Beside the pops, never metered (as step 9's):
    /// at most `limit`, the pops at the last probe plus [`MAX_WALK_FLOOR_WIDTH`].
    steps: u64,
    limit: u64,
    /// Positions probed, and probes that decided a set.
    probes: u64,
    hits: u64,
    plants: SFloorPlants,
}

impl<M: PassMask> SFloor<M> {
    fn new(min_at: u64) -> SFloor<M> {
        SFloor {
            min_at,
            waiting: BTreeMap::new(),
            asked: BTreeMap::new(),
            settled: BTreeMap::new(),
            resolved: M::ZERO,
            steps: 0,
            limit: 0,
            probes: 0,
            hits: 0,
            plants: SFloorPlants::default(),
        }
    }

    /// `id`, at `at`, met with the bits `bits`: a position to ask at.
    fn meet(&mut self, at: u64, bits: M) {
        if at >= self.min_at {
            let asked = self.asked.get(&at).copied().unwrap_or(M::ZERO);
            let bits = bits & !asked & !self.resolved;
            if bits != M::ZERO {
                *self.waiting.entry(at).or_insert(M::ZERO) |= bits;
            }
        }
    }
}

/// A floor plant's altered branch taken: counted in test builds ([`walk_floor_stats`]); nothing
/// otherwise (no plant is on outside them).
fn floor_plant_taken() {}

/// Whether the jump on f's flag alone and the walk's floor are off: in test builds while
/// `plain_walk::with` runs; never otherwise.
fn parts_b_c_off() -> bool {
    false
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
    /// The past of the run a load asks about ([`View::reaches_once`]).
    once: std::cell::RefCell<Option<Once<'a>>>,
    /// The walks rule C's questions of a check share, by external set ([`View::reaches_by_set`]).
    by_set: std::cell::RefCell<by_set::SetWalks<'a>>,
}

/// The steps a load's shared walk takes before each step of the question's own walk
/// ([`View::reaches_once`], where the two bounds it sets are).
pub(crate) const SHARED_TURN: u64 = 8;

/// One run's causal past as far as a load's questions needed it, walked once for all of them, by
/// falling lamport: a question goes on where the last one stopped. Dropped with the next run.
struct Once<'a> {
    /// The run, `(agent, start)`.
    run: (u64, u64),
    /// Per agent: its highest seq found (its line is causal, so every earlier one is in the past
    /// too), and the start of its lowest change walked through.
    found: BTreeMap<u64, (u64, u64)>,
    /// The events found and not walked through yet, by lamport, each with its change.
    next: BTreeMap<(u64, RawId), ChangeView<'a>>,
}

impl<'a> Once<'a> {
    /// No step taken yet from the run's parents `from`.
    fn of(
        view: &View<'a>,
        run: (u64, u64),
        from: &[RawId],
        in_s: &dyn Fn(RawId) -> bool,
    ) -> Option<Once<'a>> {
        let (found, next) = (BTreeMap::new(), BTreeMap::new());
        let mut o = Once { run, found, next };
        from.iter().try_for_each(|x| o.find(view, *x, in_s))?;
        Some(o)
    }

    /// `x` is in the past. An event of S is left out (S is causally closed, and no question is
    /// about S); one whose lamport can't be read is a leaf, as in [`View::reaches`].
    fn find(&mut self, view: &View<'a>, x: RawId, in_s: &dyn Fn(RawId) -> bool) -> Option<()> {
        if !in_s(x) {
            let top = &mut self.found.entry(x.agent).or_insert((x.seq, u64::MAX)).0;
            *top = x.seq.max(*top);
            let c = view.change_of(x)?;
            if let Some(l) = c.lamport_at(x.seq) {
                self.next.insert((l, x), c);
            }
        }
        Some(())
    }

    /// Whether `t`, of lamport `lt`, is in the past; `None`: not known yet. Every event found was
    /// queued by its lamport, and a queue with none above `t`'s can't lead to `t`.
    fn answer(&self, t: RawId, lt: u64) -> Option<bool> {
        if self.found.get(&t.agent).is_some_and(|f| f.0 >= t.seq) {
            return Some(true);
        }
        let more = self
            .next
            .last_key_value()
            .is_some_and(|((l, _), _)| *l > lt);
        (!more).then_some(false)
    }

    /// One step: the queued event of the highest lamport, and the parents of its change.
    fn step(
        &mut self,
        view: &View<'a>,
        head: Option<&Head>,
        in_s: &dyn Fn(RawId) -> bool,
    ) -> Option<()> {
        let ((_, x), c) = self.next.pop_last()?;
        // an agent's events leave the queue newest first: a change not below the lowest one
        // walked through was walked through
        let low = &mut self.found.get_mut(&x.agent)?.1;
        if c.start < *low {
            *low = c.start;
            match head.and_then(|h| h.line_jump(view.graph, &c)) {
                Some(j) => self.find(view, j, in_s)?,
                None => c
                    .parents
                    .iter()
                    .try_for_each(|p| self.find(view, *p, in_s))?,
            }
        }
        Some(())
    }
}

/// A walk for one question alone, as [`View::reaches`] goes (with the agent-line jumps of `head`,
/// when given), a step at a time.
struct OwnWalk {
    seen: BTreeSet<(u64, u64)>,
    stack: Vec<RawId>,
}

impl OwnWalk {
    fn of(from: &[RawId]) -> OwnWalk {
        OwnWalk {
            seen: BTreeSet::new(),
            stack: from.to_vec(),
        }
    }

    /// One step, and the answer when it gives one. `None`: a walked event is not in the view.
    fn step(
        &mut self,
        view: &View<'_>,
        t: RawId,
        lt: u64,
        head: Option<&Head>,
    ) -> Option<Option<bool>> {
        let Some(x) = self.stack.pop() else {
            return Some(Some(false));
        };
        if x.agent == t.agent {
            if x.seq >= t.seq {
                return Some(Some(true));
            }
        } else {
            let c = view.change_of(x)?;
            if c.lamport_at(x.seq).is_some_and(|l| l > lt) && self.seen.insert((c.agent, c.start)) {
                match head.and_then(|h| h.line_jump(view.graph, &c)) {
                    Some(j) => self.stack.push(j),
                    None => self.stack.extend_from_slice(c.parents),
                }
            }
        }
        Some(self.stack.is_empty().then_some(false))
    }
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
            once: std::cell::RefCell::new(None),
            by_set: std::cell::RefCell::default(),
        }
    }

    /// The change holding `id`.
    pub(crate) fn change_of(&self, id: RawId) -> Option<ChangeView<'a>> {
        // (test-only check removed)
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
        let w = View::of(g).only_in_above(&g.frontier(), &b)?;
        Some(matches!(w, Walk::Done { .. }))
    }

    /// Whether `t` is in the causal closure of `from` (inclusive: `t ∈ from` counts). `None`
    /// if `t` or a walked event is not in the view.
    ///
    /// Callers ask it only while admitting an
    /// update (or through [`Graph::covers_compacted`]), and an update whose base lacks part of
    /// the compacted prefix is refused anyway (`E182` / `E264`, step 9 of `check.rs`).
    pub(crate) fn reaches(&self, t: RawId, from: &[RawId]) -> Option<bool> {
        bench_count!(CausalWalkReaches, 1u64);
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

    /// [`View::reaches`] at a load, for `t` outside `in_s` and not compacted, and the parents `from`
    /// of `run`: one walk, shared by every question about the run ([`Once`]), and a walk for this
    /// question alone ([`OwnWalk`]) take turns, [`SHARED_TURN`] steps to one, and the first to
    /// answer ends both. The shared walk goes by falling lamport, so it crosses a long recent
    /// branch before it reaches a target a short way back; the question's own walk may find that
    /// target first.
    ///
    /// A load has no limit on these steps, so for every graph (a step reads one change and its
    /// parents, which an update's limits bound):
    ///
    /// - a question takes at most `SHARED_TURN + 1` = 9 times the steps of its own walk. If that
    ///   walk alone answers at its step `n`, it has taken at most `n - 1` steps without an
    ///   answer, each after a turn of 8; so at most `n` turns of 8 begin, and `n` own steps.
    /// - all the questions about one run take at most `1 + 1 / SHARED_TURN` = 9/8 times the steps
    ///   of one crossing of the run's past. The shared walk keeps its place between questions and
    ///   queues an event once (what leads to an event has a higher lamport, so it left the queue
    ///   before), so its steps are one crossing at most; and each own step follows 8 of them.
    pub(crate) fn reaches_once(
        &self,
        run: (u64, u64),
        from: &[RawId],
        t: RawId,
        head: Option<&Head>,
        in_s: &dyn Fn(RawId) -> bool,
    ) -> Option<bool> {
        bench_count!(CausalWalkReachesOnce, 1u64);
        let r = self.walk_once(run, from, t, head, in_s)?;
        Some(r)
    }

    /// [`View::reaches_once`]'s walks.
    fn walk_once(
        &self,
        run: (u64, u64),
        from: &[RawId],
        t: RawId,
        head: Option<&Head>,
        in_s: &dyn Fn(RawId) -> bool,
    ) -> Option<bool> {
        let lt = self.lamport_of(t)?;
        let shared_lt = lt;
        let mut slot = self.once.borrow_mut();
        if slot.as_ref().is_none_or(|o| o.run != run) {
            *slot = Some(Once::of(self, run, from, in_s)?);
        }
        let o = slot.as_mut()?;
        self.turns(o, from, (t, lt), shared_lt, head, in_s)
    }

    /// Whether `t`, of lamport `lt`, is in the past of `from`: the shared walk `o` of it and a walk
    /// for this question alone take turns ([`View::reaches_once`]). `shared_lt`: `lt`, the lamport
    /// the shared walk goes down to (a test-only bug stops it early).
    fn turns(
        &self,
        o: &mut Once<'a>,
        from: &[RawId],
        (t, lt): (RawId, u64),
        shared_lt: u64,
        head: Option<&Head>,
        in_s: &dyn Fn(RawId) -> bool,
    ) -> Option<bool> {
        let (mut own, mut turn) = (None, 0);
        loop {
            // (test-only check removed)
            if let Some(a) = o.answer(t, shared_lt) {
                return Some(a);
            }
            let turn_of_own = true;
            self.add_pop();
            if turn < SHARED_TURN || !turn_of_own {
                turn += 1;
                o.step(self, head, in_s)?;
                continue;
            }
            turn = 0;
            let own = own.get_or_insert_with(|| OwnWalk::of(from));
            if let Some(a) = own.step(self, t, lt, head)? {
                return Some(a);
            }
        }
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
        self.walk(
            f,
            b,
            false,
            over,
            self.jumps(),
            self.settles(),
            &mut None,
            None,
            false,
        )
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
            None,
            false,
        )
    }

    /// [`View::only_in_above`] metered: after each pop `over(pops, crossed)` is asked, as in
    /// [`View::only_in`], and past it the walk stops with [`Walk::OverBudget`]. The door's step 9
    /// (one budget for both paths) needs d and the per-author counts
    /// alone: the changes the jump on f's flag alone skips are counted in `skipped`, never listed
    /// one by one, so `crossed` holds the popped crossed changes only. Otherwise a walk that
    /// finishes returns what the unmetered one does: same meter (`over` is asked with every crossed
    /// change counted), same outcome; d is `crossed.len() + skipped.total`. `skipped` is reset
    /// first.
    ///
    /// **The floor**: this walk alone, on the
    /// graph itself (no pending runs), takes the in-walk prefix-frontier floor, so its pops are at
    /// most the unmetered walk's (the same queue order; the floor only takes events off it); its
    /// probe steps are in `skipped.probe_steps`, its raises in `skipped.floor_hits`.
    pub(crate) fn only_in_above_counted_metered(
        &self,
        f: &[RawId],
        b: &[RawId],
        over: &dyn Fn(u64, u64) -> bool,
        skipped: &mut Skipped,
    ) -> Option<Walk> {
        *skipped = Skipped::default();
        let (jump, settle) = (self.jumps(), self.settles());
        // test builds: off under `plain_walk`
        let use_floor = settle && self.pending.is_empty() && !parts_b_c_off();
        let w = self.walk(
            f,
            b,
            true,
            over,
            jump,
            settle,
            &mut None,
            Some(&mut *skipped),
            use_floor,
        )?;
        Some(w)
    }

    /// - an event is open while it lacks IN_F or any set's bit; an S-maximal one while it has IN_F
    ///   and lacks a set's bit;
    /// - an S-maximal event settled (or popped) with IN_F and without set i's bit is set i's
    ///   witness: its closure lacks S;
    /// - the agent-line inheritance is kept per bit; the jump fires on any flags
    ///   (a line only the head holds is jumped too; the accepted cost
    ///   caveat: it may pop more than the most of the single walks, never past their sum).
    ///
    /// `f` is the graph's frontier (asserted in debug builds; its one caller, the per-run S
    /// check, passes it): every event the pass reaches is in closure(`f`).
    ///
    /// For each set the answer is `only_in_above(f, set)`'s (`Walk::Done` or not). `over(pops)` is
    /// asked after every pop: past it the pass stops, `SetsWalk::OverBudget`. `None`: an event
    /// outside the view, or a jump below S (the caller's typed Invariant). With S empty every set
    /// holds it (no walk).
    ///
    /// **The floor.** Stopping when nothing is open alone, a pass walks an unseen change down to S,
    /// and with it every change the sets hold, however many (`open` falls to 0 only once every
    /// queued event has every bit). But S is inside closure(`F_p`) for every `F_p`, the frontier of
    /// the changes applied at `≤ p`, with `p` at or above the latest compacted change and every
    /// maximal event of S. So once a set's closure is known to hold such an `F_p`, it holds S and
    /// the set is decided; the pass ends when every set is, by the floor or by a witness. A set with
    /// a witness is never decided by the floor. Nothing is taken off the queue and its order is the
    /// same, so the pass pops a prefix of what it would pop without the floor. The probes are
    /// beside the pops ([`SFloor::steps`]): never asked of `over`.
    pub(crate) fn sets_hold_s(
        &self,
        f: &[RawId],
        sets: &[Vec<RawId>],
        over: &dyn Fn(u64) -> bool,
    ) -> Option<SetsWalk> {
        debug_assert!(
            self.pending.is_empty() && {
                let mut a = f.to_vec();
                a.sort_unstable();
                a.dedup();
                let mut h = self.graph.frontier();
                h.sort_unstable();
                h.dedup();
                a == h
            },
            "site 11's one pass runs from the graph's frontier, with no pending runs"
        );
        let pass = |floored: bool| {
            if sets.len() <= ONE_PASS_SETS {
                self.sets_hold_s_w::<u32>(f, sets, over, floored)
            } else {
                self.sets_hold_s_w::<u128>(f, sets, over, floored)
            }
        };
        self.sets_hold_s_passes(sets, pass)
    }

    /// [`View::sets_hold_s`]'s passes: the floored one.
    fn sets_hold_s_passes(
        &self,
        _sets: &[Vec<RawId>],
        pass: impl Fn(bool) -> Option<SetsWalk>,
    ) -> Option<SetsWalk> {
        pass(true)
    }

    /// **The floor's question** at position `p` (the passes of [`View::sets_hold_s`]): the sets of
    /// `want` whose closure is known to hold all of `F_p`, the frontier of the changes applied at
    /// `≤ p`. Every maximal event of S is at or below [`SFloor::min_at`], so at such a `p` at or
    /// above it S is inside closure(`F_p`), and a set holding `F_p` holds S.
    ///
    /// `F_p`'s width comes from the apply-position index; its events are counted from the ones the
    /// pass has met: queued above S, a maximal event of S (settled or not), and on the line of an
    /// agent popped with a set's bit, its last change at `≤ p`. A set holds an event whose flag
    /// has its bit, or that is at or below the highest event of its agent popped with the bit. The
    /// width met and a set holding each one: that set holds `F_p`. One short: no answer.
    ///
    /// **A compacted event is counted as held by its own flag alone**, unlike in step 9's floor: here
    /// nothing has shown yet that the set holds S. It has no entry, so that it is in `F_p` is known
    /// only while it is in the graph's frontier (no change names it); covered since, it isn't met,
    /// and the probe has no answer.
    fn s_floor_probe<M: PassMask>(
        &self,
        p: u64,
        want: M,
        popped: (RawId, M),
        q: &SPass<'_, M>,
        fl: &mut SFloor<M>,
    ) -> M {
        let g = self.graph;
        // planted SFloorOneTooHigh: the width of the change below, the frontier of this one
        let at_w = p.saturating_sub(u64::from(fl.plants.one_too_high));
        let Some((_, w)) = g.prefix_counts(at_w) else {
            return M::ZERO;
        };
        if w == 0 || w > MAX_WALK_FLOOR_WIDTH || fl.steps >= fl.limit {
            return M::ZERO;
        }
        fl.probes += 1;
        let width = w as usize;
        let in_f_p = |e: RawId| {
            if g.compacted(e) {
                g.frontier.contains(&e)
            } else {
                g.in_prefix_frontier(e, p) == Some(true)
            }
        };
        // the sets holding every event of F_p, once all of them are met
        let held = |heads: &BTreeMap<RawId, M>| -> M {
            if heads.len() == width {
                heads.values().fold(want, |m, x| m & *x)
            } else {
                M::ZERO
            }
        };
        let mut heads: BTreeMap<RawId, M> = BTreeMap::new();
        // the event just popped: a chain's frontier is it alone
        let (id, flag) = popped;
        fl.steps += 1;
        if in_f_p(id) {
            heads.insert(id, flag);
        }
        let m = held(&heads);
        if m == want {
            return m;
        }
        // the queued events and S's maximal ones, from the highest lamport down
        let queued = q.by_lamport.iter().rev().chain(q.s_max.iter().rev());
        let queued = queued.map(|(&(_, a, s), &flag)| (RawId::new(a, s), flag));
        for (e, flag) in queued.chain(fl.settled.iter().map(|(e, flag)| (*e, *flag))) {
            if fl.steps >= fl.limit {
                return M::ZERO;
            }
            fl.steps += 1;
            if in_f_p(e) {
                let slot = heads.entry(e).or_insert(M::ZERO);
                *slot |= flag;
            }
        }
        let m = held(&heads);
        if m == want {
            return m;
        }
        // the lines popped with a set's bit: each one's last change at p or below
        for (&a, rec) in q.seen {
            if fl.steps >= fl.limit {
                return M::ZERO;
            }
            fl.steps += 1;
            let Some(log) = g.agents.get(&a) else {
                continue;
            };
            let i = log.entries.partition_point(|x| x.at.get() <= p);
            let Some(top) = i
                .checked_sub(1)
                .and_then(|j| log.entries.get(j))
                .and_then(|x| x.end().checked_sub(1))
                .map(|s| RawId::new(a, s))
            else {
                continue;
            };
            if in_f_p(top) {
                let slot = heads.entry(top).or_insert(M::ZERO);
                for (i, r) in rec.iter().enumerate() {
                    if *r > top.seq {
                        *slot |= M::bit(i);
                    }
                }
            }
        }
        held(&heads)
    }

    /// Probe the floor at `p` for the sets of `want` not asked there before; a set it decides joins
    /// [`SFloor::resolved`]. `pops`: the pass's so far (the steps' limit).
    fn s_floor_ask<M: PassMask>(
        &self,
        p: u64,
        want: M,
        popped: (RawId, M),
        q: &SPass<'_, M>,
        fl: &mut SFloor<M>,
        pops: u64,
    ) {
        let asked = fl.asked.entry(p).or_insert(M::ZERO);
        let want = want & !*asked & !fl.resolved;
        *asked |= want;
        if want == M::ZERO {
            return;
        }
        fl.limit = pops.saturating_add(u64::from(MAX_WALK_FLOOR_WIDTH));
        let m = self.s_floor_probe(p, want, popped, q, fl);
        if m != M::ZERO {
            fl.hits += 1;
            fl.resolved |= m;
        }
        debug_assert!(
            fl.steps <= fl.limit,
            "the per-run S check's floor took {} steps past its limit {}",
            fl.steps,
            fl.limit
        );
    }

    /// The least position the floor may be asked at: the latest of every compacted change's and of
    /// S's maximal events' (a compacted one has no entry, and is at most the first). `None` without
    /// the apply-position index, with runs pending, or with a maximal event of S outside the
    /// graph: no floor.
    pub(super) fn s_floor_min(&self) -> Option<u64> {
        let g = self.graph;
        if !g.cut_index_ok || !self.pending.is_empty() {
            return None;
        }
        let mut min = g.compacted_max_at;
        for s in &g.stable {
            if !g.compacted(*s) {
                min = min.max(g.entry_of(*s)?.at.get());
            }
        }
        Some(min)
    }

    /// What a pass's floor did, counted: its steps (the bench counters), and in test builds all of it.
    fn s_floor_out<M: PassMask>(sf: Option<&SFloor<M>>, walked: bool, index_off: bool) {
        bench_count!(SetsHoldSProbe, sf.map_or(0, |x| x.steps));
        let _ = (sf.map(|x| (x.probes, x.hits)), walked, index_off);
    }

    /// [`View::sets_hold_s`] at mask `M`'s width.
    fn sets_hold_s_w<M: PassMask>(
        &self,
        f: &[RawId],
        sets: &[Vec<RawId>],
        over: &dyn Fn(u64) -> bool,
        floored: bool,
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
        // the floor: the positions of the sets' own events, each asked at a pop (below), never before one
        let walked = open > 0;
        let mut sf: Option<SFloor<M>> = if floored && walked {
            self.s_floor_min().map(SFloor::new)
        } else {
            None
        };
        if let Some(sf) = sf.as_mut() {
            for (i, set) in sets.iter().enumerate() {
                for e in set.iter().filter_map(|id| g.entry_of(*id)) {
                    sf.meet(e.at.get(), bit(i));
                }
            }
        }
        // every set decided, at least one by the floor: the pass is over
        let decided = |sf: &Option<SFloor<M>>, lacking: M| {
            sf.as_ref()
                .is_some_and(|f| f.resolved != M::ZERO && (f.resolved | lacking) == all)
        };
        #[cfg(debug_assertions)]
        let mut last_lamport = u64::MAX;
        while open > 0 {
            while let Some((&k, _)) = s_max.last_key_value() {
                if open == 0 || by_lamport.last_key_value().is_some_and(|(t, _)| *t > k) {
                    break;
                }
                let ((_, a, s), fl) = s_max.pop_last()?;
                count!(CountPrSettles, 1);
                if is_open(fl, At::Frontier) {
                    open -= 1;
                }
                if fl & in_f != M::ZERO {
                    lacking |= all & !fl;
                }
                if let Some(x) = sf.as_mut() {
                    x.settled.insert(RawId::new(a, s), fl);
                }
            }
            if open == 0 || decided(&sf, lacking) {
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
                Self::s_floor_out(sf.as_ref(), walked, floored && !g.cut_index_ok);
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
            // the agent-line jump on any flags: this pass counts
            // nothing, it carries flags down to S's maximal events, and a skipped event pushed
            // later takes back every set's bit from `seen`. No inheritance of f's flag is needed:
            // f is the frontier, so every event the pass can reach is in closure(f) and carries
            // f's flag whatever pushes it (as `only_in_above` writes for its own f).
            let jump_to = if self.jumps() && lower.is_none() {
                self.jump_target(id, &c, 3, mark, true, &by_id)?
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
            // the floor: an event popped with an undecided set's bit, and every position met so far
            // at or above its own (what the set holds above it in the walk's order is met)
            if let Some(x) = sf.as_mut() {
                let undecided = bits & !x.resolved & !lacking;
                if undecided != M::ZERO && !x.waiting.is_empty() {
                    let here = g.entry_of(id)?.at.get();
                    let q = SPass {
                        by_lamport: &by_lamport,
                        s_max: &s_max,
                        seen: &seen,
                    };
                    while let Some((&p, &want)) = x.waiting.last_key_value() {
                        if p < here {
                            break;
                        }
                        x.waiting.pop_last();
                        self.s_floor_ask(p, want, (id, flag), &q, x, pops);
                    }
                }
            }
            if decided(&sf, lacking) {
                break;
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
                if let Some(x) = sf.as_mut().filter(|_| fl & all != M::ZERO) {
                    if let Some(e) = g.entry_of(t) {
                        x.meet(e.at.get(), fl & all);
                    }
                }
                push(t, fl, &mut by_lamport, &mut by_id, &mut s_max, &mut open)?;
            }
        }
        Self::s_floor_out(sf.as_ref(), walked, floored && !g.cut_index_ok);
        let resolved = sf.as_ref().map_or(M::ZERO, |f| f.resolved);
        let honest = true;
        debug_assert!(
            !honest || resolved & lacking == M::ZERO,
            "the per-run S check's floor holds S for a set the pass found lacking it"
        );
        Some(SetsWalk::Done {
            holds: (0..sets.len())
                .map(|i| resolved & bit(i) != M::ZERO || lacking & bit(i) == M::ZERO)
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
    ///
    /// **The changes the jump on f's flag alone skips**: with `counted`
    /// `None` they are listed in the result's `crossed`, each by its `(agent, start)` (the
    /// result is the plain walk's, for callers that need the IDs); with `Some` they are counted
    /// there instead, in total and per author, and `crossed` holds the popped crossed changes
    /// alone (a skipped change is never popped). The pops, the meter and the outcome are the
    /// same either way: `over` is asked with every crossed change counted.
    ///
    /// **The floor** (`use_floor`: step 9's walk alone, floored, settled, unrecorded, with the
    /// apply-position index on). The queue order is
    /// unchanged. On popping an event `id` with both flags at its change's position `p`, the walk
    /// checks whether `F_p` (the frontier of the changes at positions `≤ p`) is inside
    /// closure(`b`): `id` is in `F_p`, and every other member is a queued event with both flags or
    /// below an event of its agent popped with b's flag; and `p` is at or above every compacted
    /// change and every maximal event of S. Then every event at a position `≤ p` is in
    /// closure(`F_p`) ⊆ closure(`b`): the floor rises to `p`, every queued event at or below it
    /// and every queued maximal event of S is taken off the queue (closed: both flags), `id` is
    /// not descended, and every later push at or below it is dropped. The answer is the walk's
    /// without the floor; the pops never more. The probe's own work (`floor_probe_steps`) is
    /// bounded: a probe starts only while its steps are at most the pops, and stops past the pops
    /// plus [`MAX_WALK_FLOOR_WIDTH`]; it is returned in `counted`, never asked of `over`.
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
        mut counted: Option<&mut Skipped>,
        use_floor: bool,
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
            /// the floor: the queued events by `(apply position, agent, seq)`, so a
            /// raise takes those at or below it off in one range (empty without the floor)
            by_at: BTreeSet<(u64, u64, u64)>,
        }
        impl Q {
            fn push(&mut self, l: u64, id: RawId, flag: u8, at: At, pos: Option<u64>) {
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
                if let Some(x) = pos {
                    self.by_at.insert((x, id.agent, id.seq));
                }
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
            by_at: BTreeSet::new(),
        };
        /// The floor's state, per walk.
        struct Floor {
            /// on: step 9's walk, floored, settled, unrecorded, the index on (`cut_index_ok`)
            on: bool,
            /// `b_at_floor`: every event at a position at or below it is in closure(b) (0: none)
            b_at: u64,
            /// above it no `F_p` can be inside closure(b): an event at or below `p` lacks b's flag
            max_valid_p: u64,
            /// the least `p` the floor may take: the latest position of a compacted change or of
            /// a maximal event of S (read once, at the first probe that gets that far)
            min_floor_at: Option<u64>,
            /// the last position probed (each probed once in a row)
            last_checked_p: u64,
            /// `floor_probe_steps`
            steps: u64,
            /// raises
            hits: u64,
        }
        let mut floor = Floor {
            on: use_floor && floored && settle && rec.is_none() && self.graph.cut_index_ok,
            b_at: 0,
            max_valid_p: u64::MAX,
            min_floor_at: None,
            last_checked_p: u64::MAX,
            steps: 0,
            hits: 0,
        };
        // the floor's probe steps and raises, into `counted` (every exit with an answer)
        fn floor_out(k: Option<&mut Skipped>, fl: &Floor) {
            if let Some(k) = k {
                k.probe_steps = fl.steps;
                k.floor_hits = fl.hits;
            }
        }
        // an event's apply position (the floor only): its change's; a compacted event's, its
        // prefix's latest (at most `compacted_max_at`, which a raised floor is at or above)
        let pos_of = |id: RawId| -> Option<u64> {
            if let Some(e) = self.graph.entry_of(id) {
                return Some(e.at.get());
            }
            if !self.graph.compacted(id) {
                return None;
            }
            Some(
                self.graph
                    .agents
                    .get(&id.agent)
                    .map_or(self.graph.compacted_max_at, |l| l.prefix().max_at.get()),
            )
        };
        // outside test builds, nothing is planted
        let [plant_disabled, plant_ignores_stable, plant_skips_check, plant_at_order] = [false; 4];
        // planted WalkUsesAtOrder: the walk itself is the plant's path
        if plant_at_order {
            floor_plant_taken();
        }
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
            // planted WalkUsesAtOrder: keyed by apply position (also a reverse causal order)
            if plant_at_order {
                return pos_of(id).map(Some);
            }
            self.readable_lamport(id).map(Some)
        };
        for (set, flag) in [(f, IN_F), (b, IN_B)] {
            for id in set {
                let a = at(*id);
                let pos = if floor.on { pos_of(*id) } else { None };
                if let Some(l) = key(*id, a)? {
                    q.push(l, *id, flag, a, pos);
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
        // the changes the jump on f's flag alone skipped, (agent, start): crossed, never popped;
        // listed when the caller wants the IDs, else counted in `counted` (`skipped_n`, the total)
        let mut skipped: Vec<(u64, u64)> = Vec::new();
        let mut skipped_n = 0u64;
        // each skipped run, `(agent, lo, hi)`: the agent's changes with starts in `lo..hi` (one per
        // jump that skips any)
        let mut ranges: Vec<(u64, u64, u64)> = Vec::new();
        let skips_counting = false;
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
                assert!(plant_at_order || _lam <= last_lamport, "a walk popped out of lamport order: ({agent}, {seq}) at {_lam} after {last_lamport}");
                last_lamport = _lam;
            }
            pops += 1;
            super::cut::step();
            if over(pops, (out.len() as u64).saturating_add(skipped_n)) {
                floor_out(counted.as_deref_mut(), &floor);
                return Some(Walk::OverBudget { pops });
            }
            q.by_id.remove(&(agent, seq));
            if let Some(r) = rec.as_mut() {
                r.insert((agent, seq), flag);
            }
            let id = RawId::new(agent, seq);
            let here = at(id);
            // the floor: the popped event's position, and off the position index
            let pop_pos = if floor.on { pos_of(id) } else { None };
            if let Some(x) = pop_pos {
                q.by_at.remove(&(x, agent, seq));
            }
            // W: an event of a compacted prefix the base's known closure lacks (its flag is final
            // here: every event handing it a flag has a higher lamport and popped already; the
            // agent-line inheritance counted too)
            if w_on
                && here == At::Above
                && flag & IN_B == 0
                && self.graph.compacted(id)
                && !seen_b.get(&agent).is_some_and(|x| *x > seq)
            {
                floor_out(counted.as_deref_mut(), &floor);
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
            // the floor: an event popped with f's flag alone is outside closure(b)
            // and in closure(F_p) for every p at or above its position: no such F_p is inside it
            if let Some(x) = pop_pos.filter(|_| flag == IN_F) {
                floor.max_valid_p = floor.max_valid_p.min(x.saturating_sub(1));
            }
            // (2): popped with both flags at its change's position p, once per p in a row, while
            // the probes' steps are at most the pops: is F_p inside closure(b)?
            let probe_at = match pop_pos {
                Some(p)
                    if flag == BOTH
                        && p > floor.b_at
                        && p <= floor.max_valid_p
                        && p != floor.last_checked_p
                        && p >= self.graph.compacted_max_at
                        && floor.min_floor_at.is_none_or(|m| p >= m)
                        && floor.steps <= pops =>
                {
                    Some(p)
                }
                _ => None,
            };
            if let Some(p) = probe_at {
                floor.last_checked_p = p;
                let mut check_skipped = false;
                let raise = 'probe: {
                    // F_p's width, one lookup: none, or too wide (fallback shape (ii)), no probe
                    let Some((_, w)) = self.graph.prefix_counts(p) else {
                        break 'probe false;
                    };
                    if w == 0 || w > MAX_WALK_FLOOR_WIDTH {
                        break 'probe false;
                    }
                    floor.steps += 1;
                    if self.graph.in_prefix_frontier(id, p) != Some(true) {
                        break 'probe false;
                    }
                    // F_p's other members, each in closure(b), one agent each: a queued event with
                    // both flags, or an agent's last event at p at or below its highest event
                    // popped with b's flag. Every entry looked at is a step; past the pops +
                    // MAX_WALK_FLOOR_WIDTH steps the probe stops (its work stays bounded)
                    let heads_ok = 'scan: {
                        if w == 1 {
                            break 'scan true;
                        }
                        let limit = pops.saturating_add(u64::from(MAX_WALK_FLOOR_WIDTH));
                        let want = w as usize;
                        let mut heads: BTreeSet<u64> = BTreeSet::new();
                        heads.insert(agent);
                        for (&(_, a, s), &fl) in q.by_lamport.iter().rev() {
                            if heads.len() == want {
                                break;
                            }
                            floor.steps += 1;
                            if floor.steps > limit {
                                break 'scan false;
                            }
                            let e = RawId::new(a, s);
                            if fl == BOTH
                                && !heads.contains(&a)
                                && pos_of(e).is_some_and(|x| x <= p)
                                && self.graph.in_prefix_frontier(e, p) == Some(true)
                            {
                                heads.insert(a);
                            }
                        }
                        for (&a, &s_hi) in &seen_b {
                            if heads.len() == want {
                                break;
                            }
                            floor.steps += 1;
                            if floor.steps > limit {
                                break 'scan false;
                            }
                            if heads.contains(&a) {
                                continue;
                            }
                            let Some(log) = self.graph.agents.get(&a) else {
                                continue;
                            };
                            // the agent's last change at or below p (its line is in apply order)
                            let i = log.entries.partition_point(|x| x.at.get() <= p);
                            let Some(top) = i
                                .checked_sub(1)
                                .and_then(|j| log.entries.get(j))
                                .map(|x| RawId::new(a, x.end() - 1))
                            else {
                                continue;
                            };
                            if top.seq <= s_hi
                                && self.graph.in_prefix_frontier(top, p) == Some(true)
                            {
                                heads.insert(a);
                            }
                        }
                        heads.len() == want
                    };
                    if !heads_ok {
                        if !plant_skips_check {
                            break 'probe false;
                        }
                        // planted WalkFloorSkipsFrontierCheck: F_p's other members not all counted
                        check_skipped = true;
                    }
                    // S and every compacted change at or below p (the d cut's own guard), read
                    // once per walk, its |S| lookups counted
                    let floor_min = match floor.min_floor_at {
                        Some(m) => m,
                        None => {
                            let n = self.graph.stable.len() as u64;
                            floor.steps = floor.steps.saturating_add(n);
                            let m = self
                                .graph
                                .stable
                                .iter()
                                .filter_map(|s| self.graph.entry_of(*s).map(|e| e.at.get()))
                                .fold(self.graph.compacted_max_at, u64::max);
                            // planted WalkFloorIgnoresStable: the compacted changes' alone
                            let m = if plant_ignores_stable {
                                if m != self.graph.compacted_max_at {
                                    floor_plant_taken();
                                }
                                self.graph.compacted_max_at
                            } else {
                                m
                            };
                            floor.min_floor_at = Some(m);
                            m
                        }
                    };
                    p >= floor_min
                };
                if raise && plant_disabled {
                    // planted WalkFloorDisabled: the raise that would have happened, not taken
                    floor_plant_taken();
                } else if raise {
                    if check_skipped {
                        floor_plant_taken();
                    }
                    floor.b_at = p;
                    floor.hits += 1;
                    bench_count!(WalkFloorHit, 1u64);
                    // every maximal event of S is in closure(F_p) ⊆ closure(b): closed, none lacks
                    for (_, fl) in std::mem::take(&mut q.s_max) {
                        if is_open(fl, At::Frontier) {
                            q.open -= 1;
                        }
                    }
                    // every queued event at a position at or below p: in closure(F_p), closed
                    let above = q.by_at.split_off(&(p.saturating_add(1), 0, 0));
                    for (_, a, s) in std::mem::replace(&mut q.by_at, above) {
                        let Some(l) = q.by_id.remove(&(a, s)) else {
                            continue;
                        };
                        let fl = q.by_lamport.remove(&(l, a, s));
                        if fl.is_some_and(|fl| is_open(fl, At::Above)) {
                            q.open -= 1;
                        }
                    }
                    // `id` is not descended: every parent is at or below p
                    continue;
                }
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
            // a jump on f's flag alone: the changes strictly between the target's change and this
            // one are crossed, each counted once (the target's change pops itself; a
            // target in S or the compacted prefix leaves every held change below this one)
            if let (None, Some(t), IN_F) = (lower, jump_to, flag) {
                if !skips_counting && t.agent == agent {
                    if let Some(log) = self.graph.agents.get(&agent) {
                        let i_c = log.entries.partition_point(|e| e.start < c.start);
                        let first = log.entries.partition_point(|e| e.start <= t.seq);
                        let n = i_c.saturating_sub(first);
                        let first_e = log.entries.iter_from(first).next();
                        let lo = first_e.map(|e| e.start);
                        // never a skipped change at or below the floor's b_at (all in closure(b)).
                        // Holds given f == g.frontier() (step 9's caller), and since step (i)
                        // raises b_at only on a pop with flag == BOTH.
                        debug_assert!(
                            n == 0 || first_e.is_some_and(|e| e.at.get() > floor.b_at),
                            "a jump on f's flag alone skipped a change at or below b_at_floor"
                        );
                        if let Some(lo) = lo.filter(|_| n > 0) {
                            // the floor: the skipped changes carry f's flag alone;
                            // the first is the lowest in apply order
                            if let Some(e) = first_e.filter(|_| floor.on) {
                                let x = e.at.get().saturating_sub(1);
                                floor.max_valid_p = floor.max_valid_p.min(x);
                            }
                            // the skipped run: the starts lo..c.start of this agent's line
                            ranges.push((agent, lo, c.start));
                            skipped_n = skipped_n.saturating_add(n as u64);
                            match counted.as_deref_mut() {
                                Some(k) => {
                                    k.total = k.total.saturating_add(n as u64);
                                    let slot = k.per_agent.entry(agent).or_insert(0);
                                    *slot = slot.saturating_add(n as u64);
                                }
                                None => {
                                    for e in log.entries.iter_from(first).take(n) {
                                        skipped.push((agent, e.start));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for t in targets {
                // the floor: an event at a position at or below it is in
                // closure(F_p) ⊆ closure(b), so it has both flags and is closed: dropped
                let pos = if floor.on { pos_of(t) } else { None };
                if floor.b_at > 0 && pos.is_some_and(|x| x <= floor.b_at) {
                    continue;
                }
                let inherit = !no_inherit && seen_b.get(&t.agent).is_some_and(|x| *x > t.seq);
                let fl = if inherit { flag | IN_B } else { flag };
                let a = at(t);
                if let Some(l) = key(t, a)? {
                    q.push(l, t, fl, a, pos);
                }
            }
        }
        floor_out(counted, &floor);
        // the skipped ranges, disjoint, in order: a change is in the last one starting at or
        // before it or in none
        ranges.sort_unstable();
        let in_ranges = |x: &(u64, u64)| {
            let after = ranges.partition_point(|(a, lo, _)| (*a, *lo) <= *x);
            after
                .checked_sub(1)
                .and_then(|i| ranges.get(i))
                .is_some_and(|(a, _, hi)| *a == x.0 && x.1 < *hi)
        };
        // a change partly in S may be both crossed (above S) and a witness (its part in S)
        let uncovered = lacking
            .iter()
            .filter(|x| !out.contains(*x) && !in_ranges(x))
            .count() as u64;
        // listed: the popped crossed changes and the skipped ones, sorted; counted: the popped
        // ones alone
        let mut crossed: Vec<(u64, u64)> = out.into_iter().collect();
        if !skipped.is_empty() {
            crossed.extend(skipped);
            crossed.sort_unstable();
        }
        if floored && !lacking.is_empty() {
            return Some(Walk::BaseLacksStable {
                crossed,
                uncovered,
                pops,
            });
        }
        Some(Walk::Done { crossed, pops })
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
        let in_f_only = flag == 1;
        // the jump on f's flag alone: floored walks
        // only, with the marks, counting what it skips; the old plant took it anywhere, unmarked,
        // uncounted, stopping at the queued event itself
        let old_plant = planted!(JumpOnFOnly);
        let ignores_marks = old_plant || planted!(JumpOnFOnlyIgnoresExtChild);
        let stops_at_queued = old_plant || planted!(JumpOnFOnlyStopsAtQueuedEvent);
        // (test builds: off under `plain_walk`; the old plant stays as it was)
        let flag_ok = flag == BOTH || (in_f_only && ((floored && !parts_b_c_off()) || old_plant));
        let agent = id.agent;
        let pure = c.start > 0
            && c.parents.len() == 1
            && c.parents.first() == Some(&RawId::new(agent, c.start - 1));
        let Some(log) = self.graph.agents.get(&agent) else {
            return Some(None);
        };
        if !flag_ok || !pure || c.start < mark || log.entry_at(c.start).is_none() {
            return Some(None);
        }
        // f alone: another agent names an event inside this change, below the popped one; its
        // child may hand b's flag to the change's lower part later: the plain step
        if in_f_only && !ignores_marks && id.seq > c.start && log.has_ext_child(c.start) {
            return Some(None);
        }
        // the nearest queued event of the agent below the change, at or above S's mark; on f's
        // flag alone, the top of the change holding it (popped first, with f's flag alone, it is
        // counted; the plain step then goes down to the queued event)
        let queued = if planted!(JumpPastQueued) {
            None
        } else {
            by_id
                .range((agent, mark)..(agent, c.start))
                .next_back()
                .map(|(k, _)| k.1)
        };
        let queued = if in_f_only && !stops_at_queued {
            queued.map(|s| log.entry_of(s).map_or(s, |e| e.end() - 1))
        } else {
            queued
        };
        // the last event of the nearest change below that is not pure-line
        let i = log.ext.partition_point(|s| *s < c.start);
        let skip = usize::from(planted!(JumpSkipsExternal));
        let ext_last = i
            .checked_sub(1 + skip)
            .and_then(|j| log.ext.get(j))
            .and_then(|s| log.entry_at(*s))
            .map(|e| e.end() - 1);
        // f alone: the last event of the nearest change below that another agent names
        let ext_child_last = match (in_f_only && !ignores_marks)
            .then(|| log.ext_child_below(c.start))
            .flatten()
        {
            None => None,
            Some(s) => match log.entry_at(s) {
                Some(e) => Some(e.end() - 1),
                // a mark on no held change's start: never (pruned with the prefix); no jump
                None => return Some(None),
            },
        };
        let floor = (floored && mark > 0 && !planted!(JumpIgnoresFloor)).then(|| {
            // f alone: a change straddling S is stopped on at its top (above S, it is crossed)
            match log.entry_of(mark - 1) {
                Some(e) if in_f_only && e.end() > mark => e.end() - 1,
                _ => mark - 1,
            }
        });
        let Some(target) = [queued, ext_last, ext_child_last, floor]
            .into_iter()
            .flatten()
            .max()
        else {
            return Some(None);
        };
        // the floor assertion: the jump never lands below S
        if floored && mark > 0 && target < mark - 1 {
            return None;
        }
        // f alone: never across a compacted event above S (S moved back after a compaction; the
        // plain walk stops there, W)
        if in_f_only && !old_plant && target.saturating_add(1) < log.prefix().next {
            bench_count!(JumpCompacted, log.entries.len());
            return Some(None);
        }
        debug_assert!(target < c.start, "a jump target at or above its change");
        Some(Some(RawId::new(agent, target)))
    }
}
