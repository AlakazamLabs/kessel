//! **The update alone.** Every count here reads the decoded update's runs, ALL of them (a run this
//! replica already holds is new on another), and nothing a replica holds. A reference is answered
//! first by the two S-free tests of `Doc::ref_in_past` (the same agent; a parent on the target's line,
//! at or after it); the rest are counted, before the lamport test (which reads the target's lamport
//! from this replica: a deep compacted target reads 0). A target is INSIDE when a run of the update
//! holds it, else OUTSIDE.
//!
//! **Half 2, inside targets: the named-target sweep.** The runs are ordered by (lamport, agent,
//! start), a causal order. Run `i`'s past inside the update is the union, over its parents `p` in a
//! run `j` of the update, of `j`'s events at seq `<= p.seq` and `j`'s own past inside the update (a
//! path from a run to an event of the update never leaves the update, on a replica where that event
//! is new: no held event descends from a new one). One forward sweep per block of 64 distinct named
//! targets ORs a word per in-update parent edge: `(runs + e_in) * ceil(T / 64)` word operations,
//! one word per run held at once. Limit: `L_T`.
//!
//! **Half 1, outside targets: one floored walk per distinct external set.** `E(r)` is `r`'s parents
//! outside the update, closed through its in-update ancestors. A path from `r` to an outside target
//! leaves the update at an edge from some run's first event to one of its outside parents, which is
//! in `E(r)`; so `t` is in `r`'s past iff it is in `E(r)`'s. One walk per distinct `E` builds the
//! per-agent reach of `E`'s past (an agent's line is causal: `t` is in it iff the reach of `t`'s
//! agent is at least `t.seq`), floored at S (an optimisation only: S is down-closed) and at the
//! least lamport of the targets it answers. Its pops are at most `|E| + 2W` while a change names at
//! most one parent on any one agent's line (`MPCE-E1000`): each change above S is expanded once and
//! pushes at most twice its weight. Past that bound the walk stops: a bound fault, never the
//! sender's cost (`Refusal::Invariant`, `CAUSAL_BOUND_FAULT`).
//!
//! - `L_T` counts every run: the sweep's `(runs + e_in) * ceil(T / 64)` word operations;
//! - `L_E` counts the CANDIDATES' passes. A candidate is a run with an outside reference or an
//!   inside one the sweep answers false (the runs a walk can serve). Only a candidate's `E` is
//!   built: one pass back over its in-update parents, gathering the outside parents of the
//!   non-candidate runs it reaches and stopping at a candidate ancestor, whose set it takes
//!   (`SetBuilder`). `L_E` is the sum of the passes' work: the non-candidate runs visited, the
//!   parent edges read, the elements copied into a new set. A fold's merges carry no reference,
//!   so its chain is read once, by the run that names it, not once per merge;
//! - `K` counts the candidates' distinct sets walked.
//!
//! **A target inside a run this replica already holds** (the update resends it): the sweep's
//! answer is exact for a target in a NEW run, and for one in a resent run it is the sweep's OR the
//! walk of `E(r)`'s (a path may leave the update and come back through held events). So `K` counts
//! the runs with an outside reference OR an inside reference the sweep answers false, whose `E` is
//! not empty: both from the update alone. On a replica where the target's run is new, a false
//! sweep answer is final.
//!
//! **Past a limit:** `MPCE-E997` (`causal_check_over_limit`), the limit named, the same on every
//! replica. Never a dead end: a single run is within every limit (its in-update targets are its
//! own agent's, answered by the same-agent test; one external set; `|E|` at most its parents), and
//! the parts encoder closes a part before it would pass one ([`PartCounter`]).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use crate::codec::{ElemOpKind, EventRun, LeftOrigin, RightOrigin, Segment};

use crate::bridge::raw;
use crate::graph::causal::{Head, View};
use crate::graph::pset::{PHasher, PSet, PSetKey, PSig};
use crate::graph::RawId;

pub(crate) const K_MAX: u64 = 16;
/// The most word operations of one update's named-target sweep, `(runs + e_in) * ceil(T / 64)`
/// (2^24; the honest maximum was 2,439,878).
pub(crate) const LT_MAX: u64 = 1 << 24;
pub(crate) const LE_MAX: u64 = 1 << 18;

/// P: the most distinct content-run external sets one part names (64, the per-run S check's
/// one-pass walk on a u128 mask). Each run's set is the one set-key function's
/// (`graph::set_key::content_run_set`): at the encoder "held" is outside the part, at the door the
/// replica holds it, and on every part the encoder emits the two agree (the equality row).
pub(crate) const P_MAX: u64 = 64;

/// The bound fault's name: a planned walk past `|E| + 2W` pops.
pub(crate) const CAUSAL_BOUND_FAULT: &str = "the causal-past walk passed its proven bound";

pub(crate) const PLAN_NO_RUN: &str =
    "a causal-past query named a run its update's plan doesn't hold";

/// A limit an update passes: its name (`K`, `L_T` or `L_E`), the update's value, the limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Over {
    pub(crate) limit: &'static str,
    pub(crate) value: u64,
    pub(crate) max: u64,
}

impl Over {
    /// The limit, typed (`MPCE-E982`'s cause at a sender).
    pub(crate) fn kind(&self) -> crate::refusal::CausalLimit {
        match self.limit {
            "K" => crate::refusal::CausalLimit::ExternalSets,
            "L_T" => crate::refusal::CausalLimit::TargetSweepOps,
            "P" => crate::refusal::CausalLimit::PartExternalSets,
            _ => crate::refusal::CausalLimit::ExternalSetWork,
        }
    }
}

/// Whether a run carries merges only (a fold's): its set carries forward, but isn't counted in P.
fn merge_only(r: &EventRun) -> bool {
    !r.segments.is_empty() && r.segments.iter().all(Segment::is_merge)
}

/// Whether an event lies inside one of `runs` (the part's own runs).
fn part_inside(runs: &[EventRun]) -> impl Fn(RawId) -> bool {
    let mut at: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    for r in runs {
        at.insert(
            (r.agent.get(), r.seq.get()),
            r.seq.get().saturating_add(r.len().unwrap_or(0)),
        );
    }
    move |p: RawId| {
        at.range(..=(p.agent, p.seq))
            .next_back()
            .is_some_and(|((a, _), e)| *a == p.agent && p.seq < *e)
    }
}

/// The distinct sets a P count has seen, by length and hash, each with one representative (an
/// O(1) share of the set): a set is new when no representative with its signature holds the same
/// elements ([`PSet::same`]). Exact, as a `BTreeSet<Vec<RawId>>` of the materialized sets was.
#[derive(Default)]
pub(crate) struct DistinctSets {
    by_sig: BTreeMap<PSig, Vec<PSet>>,
    n: u64,
}

impl DistinctSets {
    /// Whether `s` is one of the sets seen.
    pub(crate) fn contains(&self, s: &PSet) -> bool {
        self.by_sig
            .get(&s.sig())
            .is_some_and(|v| v.iter().any(|x| x.same(s)))
    }

    /// Add `s`; whether it was new.
    pub(crate) fn insert(&mut self, s: &PSet) -> bool {
        if self.contains(s) {
            return false;
        }
        self.by_sig.entry(s.sig()).or_default().push(s.clone());
        self.n += 1;
        true
    }

    /// How many distinct sets.
    pub(crate) fn len(&self) -> u64 {
        self.n
    }
}

/// P of `runs`: the distinct external sets of its content runs, each run's
/// set the one set-key function's (`graph::set_key::content_run_set`: its held parents, and the
/// sets of the in-update runs holding its other parents, earlier in causal order), `held` the
/// caller's. Equal to the materialized count (`p_keys`, test builds), at a cost linear in the
/// update along a fold: a run's set is the persistent set ([`PSet`]) of
/// an in-update parent, TAKEN when this run is its last reader (a merge-only chain grows one set
/// in place, (c)) and shared otherwise (each insert then copies only its path, (a)), plus the
/// other parents' elements.
pub(crate) fn p_count<'r>(
    runs: impl IntoIterator<Item = &'r EventRun>,
    held: &dyn Fn(RawId) -> bool,
    key: &PSetKey,
) -> u64 {
    let mut rs: Vec<&EventRun> = runs.into_iter().collect();
    rs.sort_by_key(|r| (r.lamport, r.agent, r.seq));
    // pass 1: each run's held parents and in-update parent runs (earlier in the order, as the
    // materialized sets read them), and how many later runs read each run's set
    let mut at: BTreeMap<(u64, u64), (u64, usize)> = BTreeMap::new();
    let mut heldp: Vec<Vec<RawId>> = Vec::with_capacity(rs.len());
    let mut from: Vec<Vec<usize>> = Vec::with_capacity(rs.len());
    let mut readers: Vec<u32> = vec![0; rs.len()];
    for (i, r) in rs.iter().enumerate() {
        let (mut hp, mut js) = (Vec::new(), Vec::new());
        for p in r.parents.iter().map(|p| raw(*p)) {
            if held(p) {
                hp.push(p);
            } else if let Some((_, (_, j))) = at
                .range(..=(p.agent, p.seq))
                .next_back()
                .filter(|((a, _), (e, _))| *a == p.agent && p.seq < *e)
            {
                js.push(*j);
            }
        }
        js.sort_unstable();
        js.dedup();
        for j in &js {
            if let Some(c) = readers.get_mut(*j) {
                *c += 1;
            }
        }
        let end = r.seq.get().saturating_add(r.len().unwrap_or(0));
        at.insert((r.agent.get(), r.seq.get()), (end, i));
        heldp.push(hp);
        from.push(js);
    }
    // pass 2: the sets, each from its largest parent set (taken by its last reader), then the
    // other parent sets and the held parents; the content runs' sets counted
    let h = PHasher::new(key);
    let mut sets: Vec<PSet> = Vec::with_capacity(rs.len());
    let mut seen = DistinctSets::default();
    for (i, r) in rs.iter().enumerate() {
        let js = from.get(i).map_or(&[][..], Vec::as_slice);
        let base = js
            .iter()
            .copied()
            .max_by_key(|j| sets.get(*j).map_or(0, PSet::len));
        let mut set = PSet::default();
        if let Some(b) = base {
            if let Some(c) = readers.get_mut(b) {
                *c -= 1;
                set = match (*c, sets.get_mut(b)) {
                    (0, Some(s)) => std::mem::take(s),
                    (_, Some(s)) => s.clone(),
                    _ => PSet::default(),
                };
            }
        }
        for &j in js.iter().filter(|j| Some(**j) != base) {
            if let Some(other) = sets.get(j) {
                set.union_with(&h, other);
            }
            if let Some(c) = readers.get_mut(j) {
                *c -= 1;
                if *c == 0 {
                    if let Some(s) = sets.get_mut(j) {
                        *s = PSet::default();
                    }
                }
            }
        }
        for &p in heldp.get(i).map_or(&[][..], Vec::as_slice) {
            set.insert(&h, p);
        }
        if !merge_only(r) {
            seen.insert(&set);
        }
        sets.push(set);
    }
    seen.len()
}

/// `runs`' P as one part encodes them: "held" is outside the part. Past [`P_MAX`]: the limit
/// passed (`P`), unless the limits are lifted (test builds).
/// `key` is the caller's ([`PSetKey`]: the replica's, from its store secret).
pub(crate) fn part_p(runs: &[EventRun], key: &PSetKey) -> Result<u64, Over> {
    let inside = part_inside(runs);
    let p = p_count(runs, &|q| !inside(q), key);
    let lifted = false;
    if p > P_MAX && !lifted {
        return Err(Over {
            limit: "P",
            value: p,
            max: P_MAX,
        });
    }
    Ok(p)
}

/// What the plan counted, all from the update alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// The update's runs.
    pub(crate) runs: u64,
    /// Parents of a run naming an event of an earlier run of the update (the sweep's edges).
    pub(crate) e_in: u64,
    /// T: the distinct inside targets of references the S-free tests leave.
    pub(crate) t_in: u64,
    /// `(runs + e_in) * ceil(T / 64)`.
    pub(crate) word_ops: u64,
    /// `L_E`'s count: the candidates' passes' work (runs visited, parent edges read, elements
    /// copied).
    pub(crate) sum_e: u64,
    /// The distinct external sets to walk.
    pub(crate) k: u64,
    /// References left to the plan, inside and outside.
    pub(crate) refs_in: u64,
    pub(crate) refs_out: u64,
}

/// One run of the update: its agent, first seq, end seq, first event's lamport, parents, and the
/// targets its ops name.
pub(crate) struct PlanRun {
    pub(crate) agent: u64,
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) lamport: u64,
    pub(crate) parents: Vec<RawId>,
    pub(crate) refs: Vec<RawId>,
}

/// One agent's runs of the update: `(start, end, index)`, ascending by start.
type AgentRuns = Vec<(u64, u64, usize)>;

/// A named target inside the update: its run's index and its seq.
type Named = (u32, u64);

/// A query placed in its block: the query's index, its run, its bit in the block.
type Placed = (usize, usize, usize);

/// A planned inside query: the referencing run and the target.
type InsideQuery = (usize, RawId);

/// One external set walked: its set, and the targets planned on it.
struct Key {
    set: usize,
    targets: Vec<RawId>,
}

/// One walk's per-agent reach: the lamport it was floored at and the highest seq per agent.
struct Reach {
    floor: u64,
    line: BTreeMap<u64, u64>,
}

/// The targets each op of `r` names (E199's references: an insert's origins, a delete's last
/// target, each purge target's last, a structured op's origins, element and undel covers, a map
/// write's nested root). A run of one agent's events is in a past iff its last one is.
pub(crate) fn named_refs(r: &EventRun) -> Vec<RawId> {
    let last = |id: crate::EventId, len: u64| -> RawId {
        let x = raw(id);
        RawId::new(x.agent, x.seq.saturating_add(len.saturating_sub(1)))
    };
    let left = |o: &LeftOrigin| match o {
        LeftOrigin::Elem(e) => Some(raw(*e)),
        LeftOrigin::Start => None,
    };
    let right = |o: &RightOrigin| match o {
        RightOrigin::Elem(e) => Some(raw(*e)),
        RightOrigin::End => None,
    };
    let mut out = Vec::new();
    for s in &r.segments {
        match s {
            Segment::TextInsert(x) => out.extend(left(&x.left).into_iter().chain(right(&x.right))),
            Segment::TextDelete(x) => out.push(last(x.target.start, x.target.len)),
            Segment::TextPurge(x) => out.extend(x.targets.iter().map(|t| last(t.start, t.len))),
            Segment::ListInsert(x) => out.extend(left(&x.left).into_iter().chain(right(&x.right))),
            Segment::ListMove(x) => {
                out.push(raw(x.elem));
                out.extend(left(&x.left).into_iter().chain(right(&x.right)));
            }
            Segment::ListSet(x) => out.push(raw(x.elem)),
            Segment::ListElem(x) => {
                out.push(raw(x.elem));
                if x.kind == ElemOpKind::Undel {
                    out.extend(x.cover.iter().map(|c| raw(*c)));
                }
            }
            Segment::Map(x) => out.extend(x.nested.map(raw)),
            // a merge names nothing; a kind this engine doesn't know is refused by the text check
            _ => {}
        }
    }
    out
}

/// Whether the two S-free tests answer a reference of run `r` to `t`: the same agent, or a parent
/// on `t`'s line at or after it.
fn answered_free(agent: u64, parents: &[RawId], t: RawId) -> bool {
    t.agent == agent || parents.iter().any(|p| p.agent == t.agent && p.seq >= t.seq)
}

fn plan_run(r: &EventRun) -> PlanRun {
    let start = r.seq.get();
    PlanRun {
        agent: r.agent.get(),
        start,
        end: start.saturating_add(r.len().unwrap_or(0)),
        lamport: r.lamport.get(),
        parents: r.parents.iter().map(|p| raw(*p)).collect(),
        refs: named_refs(r),
    }
}

/// The run holding `id`, if one does.
fn locate(m: &BTreeMap<u64, AgentRuns>, id: RawId) -> Option<usize> {
    let v = m.get(&id.agent)?;
    let at = v.partition_point(|x| x.0 <= id.seq).checked_sub(1)?;
    let &(_, end, i) = v.get(at)?;
    (id.seq < end).then_some(i)
}

/// The sweep's word operations for these sizes.
fn word_ops(runs: u64, e_in: u64, t: u64) -> u64 {
    runs.saturating_add(e_in).saturating_mul(t.div_ceil(64))
}

/// A planned inside query and the sweep's answer.
type Answered = (InsideQuery, bool);

/// One run's place: `(agent, start, end, index)`.
type Placed4 = (u64, u64, u64, u32);

/// The runs of a plan by `(agent, start)`, dense: one binary search finds the run holding an
/// event.
struct Locator(Vec<Placed4>);

impl Locator {
    fn new(runs: &[PlanRun]) -> Locator {
        let mut v: Vec<Placed4> = runs
            .iter()
            .enumerate()
            .map(|(i, r)| (r.agent, r.start, r.end, i as u32))
            .collect();
        v.sort_unstable();
        Locator(v)
    }

    /// The run holding `id`, if one does.
    fn find(&self, id: RawId) -> Option<usize> {
        let at = self
            .0
            .partition_point(|x| (x.0, x.1) <= (id.agent, id.seq))
            .checked_sub(1)?;
        let &(a, _, end, i) = self.0.get(at)?;
        (a == id.agent && id.seq < end).then_some(i as usize)
    }

    /// The run starting at `(agent, start)`, if one does.
    fn run_at(&self, agent: u64, start: u64) -> Option<usize> {
        let i = self.find(RawId::new(agent, start))?;
        let at = self.0.partition_point(|x| (x.0, x.1) < (agent, start));
        (self.0.get(at).is_some_and(|x| x.0 == agent && x.1 == start)).then_some(i)
    }
}

/// FNV-1a over a set's events: only the BUCKET of the set table (deterministic; no ambient
/// randomness). FNV isn't collision-resistant and a sender chooses the sets, so a set is found
/// only by comparing it whole with each set of its bucket; a collision costs a comparison, never
/// an answer. A test-only bug puts every set in one bucket, so the differential shows a
/// collision changes nothing.
fn set_hash(v: &[RawId]) -> u64 {
    if false {
        return 0;
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v {
        for b in x.agent.to_le_bytes().into_iter().chain(x.seq.to_le_bytes()) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The sweep's in-update edges, flat: per run `off[i]..off[i + 1]`, each edge's earlier run and the
/// range of named targets of that run it reaches (`lo..up`, in the targets' numbering).
#[derive(Default)]
struct Edges {
    off: Vec<u32>,
    run: Vec<u32>,
    seq: Vec<u64>,
    lo: Vec<u32>,
    up: Vec<u32>,
}

/// A run's external set in the plan: built for a CANDIDATE only, so "not a candidate" is a state
/// of its own, never the empty set's index. A route reads only `Built(0)` as "no external past";
/// a non-candidate's outside target takes the capped walk (`Route::Fallback`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SetOf {
    /// Not a candidate: no set was built.
    NotCandidate,
    /// A candidate's set, its index in the sets (`Built(0)`: the empty set).
    Built(usize),
}

impl SetOf {
    /// A candidate's set index; `None` for a non-candidate.
    fn built(self) -> Option<usize> {
        match self {
            SetOf::Built(s) => Some(s),
            SetOf::NotCandidate => None,
        }
    }
}

/// The external sets of one update's candidates, built by one pass per
/// candidate: from the candidate back over its in-update parents, gathering the outside parents
/// of every non-candidate run it reaches and stopping at a candidate ancestor, whose set it takes
/// whole. The pass's work is what `L_E` counts: the non-candidate runs it visits, the parent edges
/// it reads, and the elements it copies into a new set (none when it takes one set unchanged).
/// The distinct sets are interned once, keyed by their hash, and compared whole.
struct SetBuilder {
    sets: Vec<Vec<RawId>>,
    set_ix: BTreeMap<u64, Vec<usize>>,
    /// Per run, the pass that last visited it (one epoch per pass, so marks are never cleared).
    seen: Vec<u32>,
    epoch: u32,
    stack: Vec<usize>,
}

impl SetBuilder {
    fn new(n: usize) -> SetBuilder {
        let mut set_ix = BTreeMap::new();
        set_ix.insert(set_hash(&[]), vec![0]);
        SetBuilder {
            sets: vec![Vec::new()],
            set_ix,
            seen: vec![0; n],
            epoch: 0,
            stack: Vec::new(),
        }
    }

    /// Candidate `i`'s set (its index in `sets`) and the pass's work. `parents(x)`: run `x`'s
    /// in-update parent runs (earlier ones); `ext(x)`: its outside parents (sorted); `cand` and
    /// `set_of`: the candidates and the sets built so far.
    fn pass<'a, P, X>(
        &mut self,
        i: usize,
        parents: &P,
        ext: &X,
        cand: &[bool],
        set_of: &[SetOf],
    ) -> (usize, u64)
    where
        P: Fn(usize) -> &'a [u32],
        X: Fn(usize) -> &'a [RawId],
    {
        self.epoch = self.epoch.wrapping_add(1);
        if self.seen.len() <= i {
            self.seen.resize(i + 1, 0);
        }
        let mut own: Vec<RawId> = ext(i).to_vec();
        let mut from: Vec<usize> = Vec::new();
        let mut work = 0u64;
        self.stack.clear();
        self.stack.push(i);
        if let Some(m) = self.seen.get_mut(i) {
            *m = self.epoch;
        }
        while let Some(x) = self.stack.pop() {
            for &j in parents(x) {
                work += 1;
                let j = j as usize;
                match self.seen.get_mut(j) {
                    Some(m) if *m == self.epoch => continue,
                    Some(m) => *m = self.epoch,
                    None => continue,
                }
                if cand.get(j).copied().unwrap_or(false) {
                    let s = set_of.get(j).and_then(|x| x.built()).unwrap_or(0);
                    if s != 0 {
                        from.push(s);
                    }
                } else {
                    work += 1;
                    own.extend_from_slice(ext(j));
                    self.stack.push(j);
                }
            }
        }
        from.sort_unstable();
        from.dedup();
        let s = match (own.is_empty(), from.as_slice()) {
            (true, []) => 0,
            (true, [one]) => *one,
            _ => {
                let mut u = own;
                for &j in &from {
                    u.extend_from_slice(self.sets.get(j).map_or(&[][..], Vec::as_slice));
                }
                work = work.saturating_add(u.len() as u64);
                u.sort_unstable();
                u.dedup();
                self.intern(u)
            }
        };
        (s, work)
    }

    /// `u`'s index, added when new; equal sets share one index, nothing else does.
    fn intern(&mut self, u: Vec<RawId>) -> usize {
        let h = set_hash(&u);
        let found = self.set_ix.get(&h).and_then(|c| {
            c.iter()
                .copied()
                .find(|&k| self.sets.get(k).is_some_and(|x| *x == u))
        });
        match found {
            Some(k) => k,
            None => {
                self.sets.push(u);
                self.set_ix.entry(h).or_default().push(self.sets.len() - 1);
                self.sets.len() - 1
            }
        }
    }
}

/// The plan for one update.
pub(crate) struct CausalPlan {
    loc: Locator,
    /// Per run (sorted): its external set (`SetOf`: built for a candidate only), and its key's
    /// index in `keys`.
    set_of: Vec<SetOf>,
    key_of: Vec<Option<usize>>,
    /// The distinct external sets (`sets[0]` is the empty one).
    sets: Vec<Vec<RawId>>,
    keys: Vec<Key>,
    /// The sweep's answer for each planned inside reference, sorted by the query.
    inside: Vec<Answered>,
    reach: RefCell<BTreeMap<usize, Reach>>,
}

/// How the plan answers a reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// Answered.
    Known(bool),
    /// By the walk of key `k`.
    Walk(usize),
    /// Not planned: the capped walk.
    Fallback,
    /// No part of the plan holds the asking run: an invariant ([`PLAN_NO_RUN`]).
    NoRun,
}

/// Why a planned walk stopped short.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WalkStop {
    /// Past `|E| + 2W` pops: the bound fault.
    Hole { pops: u64, bound: u64 },
    /// An event outside the view: an invariant.
    OffView,
}

/// A part's index and its key's index.
pub(crate) type PartKey = (usize, usize);

/// The part holding a run, and how it answers.
pub(crate) type Routed = (usize, Route);

/// The plans of an update's parts: a request of several
/// parts (`check_update_parts`) is planned, counted and limited PART BY PART, so every part the
/// engine cut is admitted in a request as alone. A single update is one part.
///
/// **A target in an earlier part of the same request is EXTERNAL to the later part**, as across
/// separate updates: the later part's walk of `E(r)` reaches it among the request's pending runs.
/// So is a target in a later part (a request out of causal order). With several parts, a target
/// inside the run's own part that the sweep answers false is walked too (a path may leave the part
/// through the others' pending runs), the case `K` already counts.
///
/// **Work.** Per part, each planned walk pops at most `|E| + 2 (W + W_req)`, `W_req` the weight of
/// the request's runs (pending, so not in `W`; 0 for a single update), so the part costs at most
/// `k (|E|max + 2 (W + W_req)) + (runs + e_in) ceil(T / 64)` plus its references, within `K`, `L_T`
/// and `L_E`; the request at most `parts` times that, the parts bounded by the request cap
/// (`record_limits`: `events_per_update` runs at one run a part). `W_req` needs no limit of its
/// own: it is the weight of the request's own runs, at most `parents_per_event` each,
/// which the request cap and the frame caps bound and the sender paid for in bytes.
pub(crate) struct Plans {
    parts: Vec<CausalPlan>,
    w_req: u64,
    multi: bool,
}

impl Plans {
    /// The plans of `parts` (each a part's runs, in the request's order), or the first limit a
    /// part passes.
    #[cfg(feature = "unstable-multi-writer")]
    pub(crate) fn build(parts: &[Vec<&EventRun>]) -> Result<Plans, Over> {
        Plans::build_with(parts, false)
    }

    #[cfg(feature = "unstable-multi-writer")]
    pub(crate) fn build_with(parts: &[Vec<&EventRun>], unlimited: bool) -> Result<Plans, Over> {
        let multi = parts.len() > 1;
        let w_req = if multi {
            parts
                .iter()
                .flatten()
                .map(|r| {
                    let a = r.agent.get();
                    (r.parents.iter().filter(|p| p.agent.get() != a).count() as u64).max(1)
                })
                .sum()
        } else {
            0
        };
        let mut out = Vec::with_capacity(parts.len());
        for p in parts {
            out.push(CausalPlan::build_runs_with(
                p.iter().map(|r| plan_run(r)).collect(),
                unlimited,
            )?);
        }
        Ok(Plans {
            parts: out,
            w_req,
            multi,
        })
    }

    /// The part holding the run starting at `(agent, start)`, and how it answers a reference to
    /// `t` ([`CausalPlan::route`]).
    pub(crate) fn route(&self, agent: u64, start: u64, t: RawId, held: bool) -> Routed {
        for (i, p) in self.parts.iter().enumerate() {
            if p.loc.run_at(agent, start).is_some() {
                return (i, p.route(agent, start, t, held || self.multi));
            }
        }
        (0, Route::NoRun)
    }

    /// [`CausalPlan::reaches`] of a part's key `(part, k)`, its bound raised by the request's
    /// pending weight.
    pub(crate) fn reaches(
        &self,
        (part, k): PartKey,
        t: RawId,
        lt: u64,
        view: &View<'_>,
        head: Option<&Head>,
        w: u64,
    ) -> Result<Option<bool>, WalkStop> {
        let p = self.parts.get(part).ok_or(WalkStop::OffView)?;
        p.reaches(k, t, lt, view, head, w.saturating_add(self.w_req))
    }
}

impl CausalPlan {
    /// The plan of an update whose runs are `body` (every run the update carries, held here or
    /// not), or the first limit it passes, in this order: `L_T` (before the sweep), `L_E` (while
    /// building the sets), `K` (after the sweep).
    pub(crate) fn build(body: &[EventRun]) -> Result<CausalPlan, Over> {
        CausalPlan::build_runs(body.iter().map(plan_run).collect())
    }

    /// [`CausalPlan::build`] of runs already read.
    pub(crate) fn build_runs(runs: Vec<PlanRun>) -> Result<CausalPlan, Over> {
        CausalPlan::build_runs_with(runs, false)
    }

    pub(crate) fn build_runs_with(runs: Vec<PlanRun>, unlimited: bool) -> Result<CausalPlan, Over> {
        let mut runs = runs;
        let lifted = unlimited;
        runs.sort_by_key(|r| (r.lamport, r.agent, r.start));
        let loc = Locator::new(&runs);
        let n = runs.len();
        // the references the S-free tests leave, inside and outside
        let mut c = Counts {
            runs: n as u64,
            ..Counts::default()
        };
        // (query, the target's run)
        let mut queries: Vec<InsideQuery> = Vec::new();
        let mut query_run: Vec<u32> = Vec::new();
        let mut outside: Vec<Vec<RawId>> = vec![Vec::new(); n];
        for (i, r) in runs.iter().enumerate() {
            for &t in &r.refs {
                if answered_free(r.agent, &r.parents, t) {
                    continue;
                }
                match loc.find(t) {
                    Some(j) => {
                        queries.push((i, t));
                        query_run.push(j as u32);
                        c.refs_in += 1;
                    }
                    None => {
                        if let Some(o) = outside.get_mut(i) {
                            o.push(t);
                        }
                        c.refs_out += 1;
                    }
                }
            }
        }
        // the distinct named targets inside the update, numbered by (run, seq)
        let mut named: Vec<Named> = query_run
            .iter()
            .zip(&queries)
            .map(|(&j, q)| (j, q.1.seq))
            .collect();
        named.sort_unstable();
        named.dedup();
        // the sweep's edges and each run's parents outside the update, one lookup per parent
        let mut edges = Edges::default();
        let mut ext: Vec<Vec<RawId>> = vec![Vec::new(); n];
        edges.off.push(0);
        for (i, r) in runs.iter().enumerate() {
            for &p in &r.parents {
                match loc.find(p) {
                    Some(j) if j < i => {
                        edges.run.push(j as u32);
                        edges.seq.push(p.seq);
                    }
                    Some(_) => {}
                    None => {
                        if let Some(x) = ext.get_mut(i) {
                            x.push(p);
                        }
                    }
                }
            }
            edges.off.push(edges.run.len() as u32);
        }
        c.e_in = edges.run.len() as u64;
        c.t_in = named.len() as u64;
        c.word_ops = word_ops(c.runs, c.e_in, c.t_in);
        if c.word_ops > LT_MAX && !lifted {
            return Err(Over {
                limit: "L_T",
                value: c.word_ops,
                max: LT_MAX,
            });
        }
        // half 2: the sweep
        let answers = sweep(n, &named, &mut edges, &queries, &query_run);
        let mut inside: Vec<Answered> = Vec::with_capacity(queries.len());
        let mut false_in: Vec<Vec<RawId>> = vec![Vec::new(); n];
        for (&q, &a) in queries.iter().zip(&answers) {
            inside.push((q, a));
            if !a {
                if let Some(v) = false_in.get_mut(q.0) {
                    v.push(q.1);
                }
            }
        }
        inside.sort_unstable();
        inside.dedup_by_key(|x| x.0);
        // E(r), for the CANDIDATES only: a
        // run with an outside reference or an inside one the sweep answers false, the runs a key
        // can hold. One pass per candidate over its in-update parents, in causal order, stopping
        // at a candidate ancestor (its set, built before); L_E counts the passes' work
        let cand: Vec<bool> = (0..n)
            .map(|i| {
                let o = outside.get(i).is_some_and(|v| !v.is_empty());
                o || false_in.get(i).is_some_and(|v| !v.is_empty())
            })
            .collect();
        let mut sb = SetBuilder::new(n);
        let mut set_of: Vec<SetOf> = vec![SetOf::NotCandidate; n];
        for i in 0..n {
            if !cand.get(i).copied().unwrap_or(false) {
                continue;
            }
            let parents = |x: usize| {
                let (a, z) = (
                    edges.off.get(x).copied().unwrap_or(0) as usize,
                    edges.off.get(x + 1).copied().unwrap_or(0) as usize,
                );
                edges.run.get(a..z).unwrap_or_default()
            };
            let ext_of = |x: usize| ext.get(x).map_or(&[][..], Vec::as_slice);
            let (s, cost) = sb.pass(i, &parents, &ext_of, &cand, &set_of);
            c.sum_e = c.sum_e.saturating_add(cost);
            if c.sum_e > LE_MAX && !lifted {
                return Err(Over {
                    limit: "L_E",
                    value: c.sum_e,
                    max: LE_MAX,
                });
            }
            if let Some(x) = set_of.get_mut(i) {
                *x = SetOf::Built(s);
            }
        }
        let sets = sb.sets;
        // half 1: the keys
        let mut keys: Vec<Key> = Vec::new();
        let mut key_ix: Vec<Option<usize>> = vec![None; sets.len()];
        let mut key_of: Vec<Option<usize>> = vec![None; n];
        for i in 0..n {
            let s = set_of.get(i).and_then(|x| x.built()).unwrap_or(0);
            let (o, f) = (
                outside.get(i).map_or(&[][..], Vec::as_slice),
                false_in.get(i).map_or(&[][..], Vec::as_slice),
            );
            if s == 0 || (o.is_empty() && f.is_empty()) {
                continue;
            }
            let k = match key_ix.get(s).copied().flatten() {
                Some(k) => k,
                None => {
                    keys.push(Key {
                        set: s,
                        targets: Vec::new(),
                    });
                    if let Some(x) = key_ix.get_mut(s) {
                        *x = Some(keys.len() - 1);
                    }
                    keys.len() - 1
                }
            };
            if let Some(key) = keys.get_mut(k) {
                key.targets.extend(o.iter().chain(f).copied());
            }
            if let Some(x) = key_of.get_mut(i) {
                *x = Some(k);
            }
        }
        c.k = keys.len() as u64;
        if c.k > K_MAX && !lifted {
            return Err(Over {
                limit: "K",
                value: c.k,
                max: K_MAX,
            });
        }
        Ok(CausalPlan {
            loc,
            set_of,
            key_of,
            sets,
            keys,
            inside,
            reach: RefCell::new(BTreeMap::new()),
        })
    }

    /// How a reference of the run starting at `(agent, start)` to `t` is answered, once the
    /// S-free tests and this replica's shortcuts left it; `held`: this replica's graph holds `t`.
    pub(crate) fn route(&self, agent: u64, start: u64, t: RawId, held: bool) -> Route {
        // (its one caller, `Plans::route`, calls it only after the same `run_at` found the run)
        let Some(ri) = self.loc.run_at(agent, start) else {
            return Route::NoRun;
        };
        let key = self.key_of.get(ri).copied().flatten();
        // a candidate's empty set only: a non-candidate's set was never built
        let e_empty = self.set_of.get(ri).copied() == Some(SetOf::Built(0));
        if self.loc.find(t).is_some() {
            let got = self
                .inside
                .binary_search_by(|x| x.0.cmp(&(ri, t)))
                .ok()
                .and_then(|at| self.inside.get(at))
                .map(|x| x.1);
            return match got {
                Some(true) => Route::Known(true),
                // a target in a new run: the sweep is exact
                Some(false) if !held || e_empty => Route::Known(false),
                // a target in a run this replica already holds: the sweep or E(r)'s walk
                Some(false) => key.map_or(Route::Fallback, Route::Walk),
                None => Route::Fallback,
            };
        }
        match key {
            Some(k) => Route::Walk(k),
            // no external past: an outside target is not in it
            None if e_empty => Route::Known(false),
            None => Route::Fallback,
        }
    }

    /// Whether `t` (lamport `lt`) is in the past of key `k`'s external set: its floored walk, run
    /// once and kept. `None`: the walk was floored above `lt` (a query the plan didn't count), for
    /// the capped walk to answer. `w`: the graph's W (`Graph::weight_above`).
    pub(crate) fn reaches(
        &self,
        k: usize,
        t: RawId,
        lt: u64,
        view: &View<'_>,
        head: Option<&Head>,
        w: u64,
    ) -> Result<Option<bool>, WalkStop> {
        bench_count!(CausalWalkPlanReaches, 1u64);
        let mut cache = self.reach.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(v) = cache.entry(k) {
            let key = self.keys.get(k).ok_or(WalkStop::OffView)?;
            let e = self.sets.get(key.set).map_or(&[][..], Vec::as_slice);
            // the floor from the targets above S only: a target in S is answered before the plan
            // (`ref_in_past`'s S test), and only
            // there can a lamport be unreadable (a compacted event below its kept changes), so the
            // floor reads the same on a plain and a compacted replica
            // (a target outside the view is answered "not in the past" before the plan, so it
            // never meets the floor; one above S in the view whose lamport can't be read is an
            // invariant, never a target left out of the floor: a `None` lamport is never skipped)
            let mut floor = lt;
            for &x in &key.targets {
                if view.graph.in_stable(x) {
                    continue;
                }
                match view.lamport_held(x) {
                    None => {}
                    Some((Some(l), _)) => floor = floor.min(l),
                    Some((None, _)) => return Err(WalkStop::OffView),
                }
            }
            v.insert(walk(view, head, e, floor, w)?);
        }
        let r = cache.get(&k).ok_or(WalkStop::OffView)?;
        if lt < r.floor {
            return Ok(None);
        }
        let a = r.line.get(&t.agent).is_some_and(|&s| s >= t.seq);
        Ok(Some(a))
    }
}

/// The floored walk of `e`'s past: the reach per agent, at most `|e| + 2w` pops.
fn walk(
    view: &View<'_>,
    head: Option<&Head>,
    e: &[RawId],
    floor: u64,
    w: u64,
) -> Result<Reach, WalkStop> {
    let bound = (e.len() as u64).saturating_add(w.saturating_mul(2));
    let mut stack = e.to_vec();
    let mut seen: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut line: BTreeMap<u64, u64> = BTreeMap::new();
    let mut pops = 0u64;
    let g = view.graph;
    while let Some(x) = stack.pop() {
        pops += 1;
        count!(CountRefWalkPops, 1);
        if pops > bound {
            return Err(WalkStop::Hole { pops, bound });
        }
        let r = line.entry(x.agent).or_insert(x.seq);
        *r = (*r).max(x.seq);
        // S is down-closed: nothing below an event of S is above it (an optimisation only)
        if g.in_stable(x) {
            continue;
        }
        let c = view.change_of(x).ok_or(WalkStop::OffView)?;
        let lam = c.lamport_at(x.seq);
        match lam {
            None => return Err(WalkStop::OffView),
            Some(l) if l <= floor => continue,
            Some(_) => {}
        }
        if seen.insert((c.agent, c.start)) {
            match head.and_then(|h| h.line_jump(g, &c)) {
                Some(j) => stack.push(j),
                None => stack.extend_from_slice(c.parents),
            }
        }
    }
    Ok(Reach { floor, line })
}

/// Each inside query's answer, in order: the blocked named-target sweep, over `n` runs,
/// the distinct `named` targets (sorted by run, then seq), the in-update `edges` (their target
/// ranges filled in here) and the queries (`query_run`: each target's run). Per block of 64
/// targets, run `i`'s word is the OR over its edges `(j, s)` of `j`'s word and the bits of `j`'s
/// targets at seq `<= s`: one word per run held, `(runs + e_in)` word operations per block.
fn sweep(
    n: usize,
    named: &[Named],
    edges: &mut Edges,
    queries: &[InsideQuery],
    query_run: &[u32],
) -> Vec<bool> {
    let t_count = named.len();
    // per run, its targets' range [lo, hi) in that numbering (one pass: `named` is sorted by run)
    let mut lo = vec![0u32; n + 1];
    for &(j, _) in named {
        if let Some(x) = lo.get_mut(j as usize + 1) {
            *x += 1;
        }
    }
    for i in 1..lo.len() {
        let prev = lo.get(i - 1).copied().unwrap_or(0);
        if let Some(x) = lo.get_mut(i) {
            *x += prev;
        }
    }
    let seqs: Vec<u64> = named.iter().map(|x| x.1).collect();
    let range = |j: usize| -> (usize, usize) {
        (
            lo.get(j).copied().unwrap_or(0) as usize,
            lo.get(j + 1).copied().unwrap_or(0) as usize,
        )
    };
    // each edge's reach in the numbering, once: run j's targets at seq <= s
    edges.lo.clear();
    edges.up.clear();
    for (&j, &s) in edges.run.iter().zip(&edges.seq) {
        let (a, z) = range(j as usize);
        let up = a + seqs.get(a..z).map_or(0, |v| v.partition_point(|&x| x <= s));
        edges.lo.push(a as u32);
        edges.up.push(up as u32);
    }
    // the queries by block
    let blocks = t_count.div_ceil(64);
    let mut by_block: Vec<Vec<Placed>> = vec![Vec::new(); blocks];
    for (q, (&(i, t), &j)) in queries.iter().zip(query_run).enumerate() {
        let (a, z) = range(j as usize);
        let at = a + seqs
            .get(a..z)
            .map_or(0, |v| v.partition_point(|&x| x < t.seq));
        if at < z && seqs.get(at) == Some(&t.seq) {
            if let Some(v) = by_block.get_mut(at / 64) {
                v.push((q, i, at % 64));
            }
        }
    }
    let mut out = vec![false; queries.len()];
    let mut words = vec![0u64; n];
    for (b, placed) in by_block.iter().enumerate() {
        let (b_lo, b_hi) = ((b * 64) as u32, (((b + 1) * 64).min(t_count)) as u32);
        for i in 0..n {
            let (a, z) = (
                edges.off.get(i).copied().unwrap_or(0) as usize,
                edges.off.get(i + 1).copied().unwrap_or(0) as usize,
            );
            let mut w = 0u64;
            let (rs, ls, us) = (
                edges.run.get(a..z).unwrap_or_default(),
                edges.lo.get(a..z).unwrap_or_default(),
                edges.up.get(a..z).unwrap_or_default(),
            );
            for ((&j, &l), &u) in rs.iter().zip(ls).zip(us) {
                w |= words.get(j as usize).copied().unwrap_or(0);
                let (x, y) = (l.max(b_lo), u.min(b_hi));
                if x < y {
                    let width = y - x;
                    let ones = if width >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << width) - 1
                    };
                    w |= ones << (x - b_lo);
                }
            }
            if let Some(x) = words.get_mut(i) {
                *x = w;
            }
        }
        for &(q, i, bit) in placed {
            if let Some(o) = out.get_mut(q) {
                *o = (words.get(i).copied().unwrap_or(0) >> bit) & 1 == 1;
            }
        }
    }
    out
}

/// The parts encoder's running counts for the part it is filling: [`CausalPlan::build`]'s, kept
/// as runs are added in order (a run's inside targets and parents name earlier runs, as in any
/// causal order; the encoder still checks each closed part with `build`). `add` says whether the
/// part stays within every limit with one more run. Its P sets' hasher is keyed by the caller's
/// [`PSetKey`] ([`PartCounter::new`]).
pub(crate) struct PartCounter {
    by_agent: BTreeMap<u64, AgentRuns>,
    runs: u64,
    e_in: u64,
    targets: BTreeSet<RawId>,
    sum_e: u64,
    /// Per run in the part, in order: its in-part parent runs, its outside parents, whether it
    /// is a candidate (any reference the S-free tests leave: a superset of the door's, whose
    /// exact count `build` has the last word on), and its external set.
    par_of: Vec<Vec<u32>>,
    ext_of: Vec<Vec<RawId>>,
    cand: Vec<bool>,
    set_of: Vec<SetOf>,
    sb: Option<SetBuilder>,
    keys: BTreeSet<usize>,
    p_set_of: Vec<PSet>,
    p_keys: DistinctSets,
    p_hash: PHasher,
}

impl PartCounter {
    /// An empty part's counts, its P sets keyed by `key` (the replica's set key, from its store secret).
    pub(crate) fn new(key: &PSetKey) -> PartCounter {
        PartCounter {
            by_agent: BTreeMap::new(),
            runs: 0,
            e_in: 0,
            targets: BTreeSet::new(),
            sum_e: 0,
            par_of: Vec::new(),
            ext_of: Vec::new(),
            cand: Vec::new(),
            set_of: Vec::new(),
            sb: None,
            keys: BTreeSet::new(),
            p_set_of: Vec::new(),
            p_keys: DistinctSets::default(),
            p_hash: PHasher::new(key),
        }
    }

    /// Add `r` if the part stays within K, L_T, L_E and P with it; `false`, and nothing counted,
    /// if it doesn't.
    pub(crate) fn add(&mut self, r: &EventRun) -> bool {
        let pr = plan_run(r);
        let i = self.set_of.len();
        let mut par: Vec<u32> = Vec::new();
        let mut ext: Vec<RawId> = Vec::new();
        for &p in &pr.parents {
            match locate(&self.by_agent, p) {
                Some(j) if j < i => par.push(j as u32),
                _ => ext.push(p),
            }
        }
        let e_in = par.len() as u64;
        let mut new_targets: Vec<RawId> = Vec::new();
        let (mut outside, mut inside) = (false, false);
        for &t in &pr.refs {
            if answered_free(pr.agent, &pr.parents, t) {
                continue;
            }
            if locate(&self.by_agent, t).is_some() {
                inside = true;
                if !self.targets.contains(&t) && !new_targets.contains(&t) {
                    new_targets.push(t);
                }
            } else {
                outside = true;
            }
        }
        let cand = outside || inside;
        self.par_of.push(par);
        self.ext_of.push(ext);
        self.cand.push(cand);
        let (set, cost) = if cand {
            let PartCounter {
                par_of,
                ext_of,
                cand,
                set_of,
                sb,
                ..
            } = self;
            let sb = sb.get_or_insert_with(|| SetBuilder::new(0));
            let parents = |x: usize| par_of.get(x).map_or(&[][..], Vec::as_slice);
            let ext = |x: usize| ext_of.get(x).map_or(&[][..], Vec::as_slice);
            sb.pass(i, &parents, &ext, cand, set_of)
        } else {
            (0, 0)
        };
        // P: this run's key by the one set-key function, "held" outside the part: the largest
        // in-part parent's set shared, the other in-part parents' sets and the held parents added
        let p_set = {
            let mut js: Vec<usize> = Vec::new();
            let mut held: Vec<RawId> = Vec::new();
            for &q in &pr.parents {
                match locate(&self.by_agent, q) {
                    Some(j) => js.push(j),
                    None => held.push(q),
                }
            }
            let base = js
                .iter()
                .copied()
                .max_by_key(|j| self.p_set_of.get(*j).map_or(0, PSet::len));
            let mut set = base
                .and_then(|j| self.p_set_of.get(j))
                .cloned()
                .unwrap_or_default();
            for j in js.iter().filter(|j| Some(**j) != base) {
                if let Some(other) = self.p_set_of.get(*j) {
                    set.union_with(&self.p_hash, other);
                }
            }
            for q in held {
                set.insert(&self.p_hash, q);
            }
            set
        };
        let content = !merge_only(r);
        let new_p = content && !self.p_keys.contains(&p_set);
        let p = self.p_keys.len() + u64::from(new_p);
        let runs = self.runs + 1;
        let e_all = self.e_in + e_in;
        let t = self.targets.len() as u64 + new_targets.len() as u64;
        let sum_e = self.sum_e.saturating_add(cost);
        let new_key = outside && set != 0 && !self.keys.contains(&set);
        let k = self.keys.len() as u64 + u64::from(new_key);
        if word_ops(runs, e_all, t) > LT_MAX || sum_e > LE_MAX || k > K_MAX || p > P_MAX {
            // nothing counted (a set the pass interned stays, unnamed: sets are found by content)
            self.par_of.pop();
            self.ext_of.pop();
            self.cand.pop();
            return false;
        }
        if outside && set != 0 {
            self.keys.insert(set);
        }
        let entry = if cand {
            SetOf::Built(set)
        } else {
            SetOf::NotCandidate
        };
        self.set_of.push(entry);
        if new_p {
            self.p_keys.insert(&p_set);
        }
        self.p_set_of.push(p_set);
        self.targets.extend(new_targets);
        (self.runs, self.e_in, self.sum_e) = (runs, e_all, sum_e);
        let v = self.by_agent.entry(pr.agent).or_default();
        let at = v.partition_point(|x| x.0 < pr.start);
        v.insert(at, (pr.start, pr.end, i));
        true
    }
}
