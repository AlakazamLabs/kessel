//! Admission: check a decoded update against the graph (nothing changes), then apply the
//! plan the check made.
//!
//! **The checks, in the order they run.** The order fixes which refusal an update with
//! several faults gets, so every replica refuses it with the same code.
//! 5. Contiguity: each agent's new runs continue its seqs with no gap (`MissingDeps` of the
//!    first missing seq).
//! 9. Work units. With S set, the d walk is floored at S (`View::only_in_above`):
//!    O(changes above S).
//!    Without S, the walk is metered against `2·k·(n + d)·log + c` (`Budget`,
//!    `MPCE-E960`; see `work`).

use std::collections::{BTreeMap, BTreeSet};

use crate::codec::id::AgentId;

use super::causal::{Head, SetsWalk, Skipped, View, Walk};
use super::digest::{content_digest_keyed, run_structure_keyed};
use super::ContentDigest;
use super::{valid_agent, work, DecodedRun, DecodedUpdate, Graph, RawId, COUNTER_MAX};
use crate::admit::Admission;
use crate::meter::FastPathHits;
use crate::refusal::{Refusal, WalkBoundSite};

/// What a successful check decided: the new runs in a causal order, and the costs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Indices into the update's runs: the new ones, in the order they are applied.
    pub(crate) order: Vec<usize>,
    /// The agents with new runs, sorted (`Checked::authors`).
    pub(crate) authors: Vec<u64>,
    pub(crate) d: u64,
    /// The d walk's own cost: queue items it popped (not yet bounded by d: see `work`).
    pub(crate) walk: u64,
    /// The d walk's steps: `walk` plus the floor's
    /// probe steps of the walk this check ran (none on a reused step-9 result or a d cut).
    /// Derived, never stored or compared: the meter, the bound faults and step 9's reuse read
    /// `walk` alone.
    pub(crate) walk_steps: u64,
    pub(crate) units: u64,
    /// The replica's own upkeep this check took: an owed content digest recomputed for a resend
    /// (from its records). Path-dependent, so on `Meter::maintenance_units` only,
    /// never in `units` or a sender's `charge`.
    pub(crate) maintenance: u64,
    pub(crate) charge: u64,
    pub(crate) charged_to: Option<u64>,
    pub(crate) debits: Vec<(u64, u64)>,
    /// Step 9's result with what it depended on (`Graph::check_line_checked` may take it).
    pub(crate) step9: Step9,
    /// Which way this check went.
    pub(crate) hits: FastPathHits,
}

/// Digests recomputed from the store, by `(agent, first seq)`; `None`: its record holds no content.
pub(crate) type SettledDigests = BTreeMap<(u64, u64), Option<[u8; 32]>>;

/// A held change's key where its content digest is owed, `(agent, first seq)`: what
/// `Store::owed_digests` takes.
pub(crate) type OwedKey = (u64, u64);

/// Which way step 9's d walk went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WalkPath {
    /// No new runs: no walk.
    NoWalk,
    Floored,
    /// The unfloored walk (no S, or a planted walk below S), metered against
    /// `walk_bound(n, d̂, m) + credit` with d̂ floored at nothing (`Graph::d_hat_unfloored_local`).
    Metered,
}

/// Step 9's result (d, the walk's pops, the debits) and what it was computed from: the graph
/// state (apply position, change count, S) and the bound's inputs (the update's wire size and
/// the credit). A later check of the same runs on the same graph state takes it instead of
/// walking again when its own bound is at least this one's everywhere ([`Step9::reusable`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Step9 {
    pub(crate) at: crate::codec::id::ApplyPos,
    pub(crate) changes: u64,
    pub(crate) m: u64,
    pub(crate) stable: Vec<RawId>,
    pub(crate) n: u64,
    pub(crate) credit: u64,
    pub(crate) path: WalkPath,
    pub(crate) d: u64,
    pub(crate) walk: u64,
    pub(crate) debits: Vec<(u64, u64)>,
    /// Step 6's causal order of the new runs, by `(agent, start)`: a later check of the same runs
    /// on the same state takes it instead of sorting again.
    pub(crate) order: Vec<(u64, u64)>,
    /// Whether `d` came from the d cut.
    pub(crate) from_cut: bool,
    pub(crate) d_hat: u64,
    /// B‴'s d: ⌈min(2·d̂′ + d̂‴ +
    /// A_aboveS, 3·W + A_aboveS) / 2⌉ (`stable::b3_d`), the d of `walk_bound` the verdict and the
    /// store's ceilings take. 0 with no walk.
    pub(crate) d_hat_b3: u64,
    /// The LOGICAL walk cost L = 2·d̂′ + d̂‴ + A_aboveS + |b| (`stable::logical_cost`): the proven
    /// bound on the walk's pops above S, read from the counters, the σ index and the base, never
    /// from the walk, so every
    /// replica, path (the d cut or the walk) and arrival order counts it alike. What the verdict, the
    /// store's ceilings and its running allowance meter (`walk_units(L)`); the raw pops (`walk`)
    /// decide nothing. 0 with no walk.
    pub(crate) walk_logical: u64,
    /// d̂′ of the update's base on this state ([`Graph::d_hat_prime`], floored as `d_hat`): L's
    /// changes at weight 1. 0 with no walk.
    pub(crate) d_hat_prime: u64,
}

/// Step 9's unfloored terms (d̂′, d̂‴, B‴'s d, B‴ + credit), replica-local: read only for an unfloored walk.
type UnflooredTerms = (u64, u64, u64, u64);

/// A step-9 walk (or d cut) whose raw pops passed B‴: no consistent graph reaches it, so it is a
/// bound fault (or a desync between the counters and the walk), never a sender's cost: typed,
/// counted (`Meter::walk_over_budget`), and in test builds a panic unless a test-only bug made it.
pub(crate) const WALK_BOUND_EXCEEDED: &str = "step 9 walked past its proven bound";

/// The per-content-run S walk's own bound fault: a one-pass walk popped
/// more than the Σ of L over its sets (per set L_set = 2·d̂′ + d̂‴ + A_aboveS + |set|). Typed in release
/// (`Refusal::WalkBoundExceeded`, site `PerRunStableWalk`, MPCE-E990), a panic in test builds unless
/// a test-only bug made it; this text is the test panic's.
pub(crate) const PER_RUN_WALK_BOUND_FAULT: &str = "the per-run S walk popped past its set's L";

/// Which check a walk's bound fault fired at, before it is a [`WalkBoundSite`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum HoleAt {
    /// Step 9's walk, at the check's site.
    Step9(Site),
    /// A record's raw walk past its ceiling (`Graph::record_walk_bound_fault`).
    RecordCeiling,
    /// The per-content-run S walk.
    PerRunStableWalk,
}

/// A walk's bound fault as the refusal every bound fault returns (one variant, its site named, by this
/// one mapping). Its work is stamped by the door
/// (`Doc::charge_refused`).
pub(crate) fn bound_fault(at: HoleAt) -> Refusal {
    let site = match at {
        HoleAt::Step9(Site::Door) => WalkBoundSite::DoorWalk,
        HoleAt::Step9(Site::Append) => WalkBoundSite::StoreWriteWalk,
        HoleAt::Step9(Site::Replay) => WalkBoundSite::LoadReplayWalk,
        HoleAt::RecordCeiling => WalkBoundSite::RecordCeiling,
        HoleAt::PerRunStableWalk => WalkBoundSite::PerRunStableWalk,
    };
    Refusal::WalkBoundExceeded {
        site,
        spent: crate::refusal::WorkSpent::ZERO,
    }
}

/// One new run in the per-run S check: its first event and, for a content run, its external set.
type RunSet = (RawId, Option<usize>);

/// An update's merge runs by `(agent, end)`, the first of each in the update's order.
type MergesByEnd<'a> = BTreeMap<(u64, u64), &'a DecodedRun>;

/// A run's one in-update ancestor: its held, and its set's tops on the run's own agents.
type OneAncestor = (u64, Vec<u64>);

/// A distinct external set and the first run that has it; materialized for the walk.
type FirstSet = (super::pset::PSet, usize);
type DistinctSet = (Vec<RawId>, usize);

/// A decision that skipped an unreadable lamport (a compacted event below its prefix's kept
/// changes) where the run's own past does not hold S. Typed at a load's replay
/// (`Refusal::Invariant`, `MPCE-E990`); a panic in test builds
/// ([`Graph::unread_lamport_outside_s`]). At the door the per-content-run S check has refused such
/// a run first (`MPCE-E264` / `MPCE-E182`); at Append the change is an update the door admitted or
/// this host's own edit, whose parents are its frontier. Never a stand-in value.
pub(crate) const UNREAD_LAMPORT_OUTSIDE_S: &str =
    "a decision on an unreadable lamport in a past that lacks S";

/// The refusal a check returns when a reused step-6 order disagrees with the sort (test and
/// debug builds, where both run): a bug, never an update's fault.
pub(crate) const STEP6_STALE: Refusal = Refusal::Invariant {
    name: "a reused step-6 order disagrees with the sort",
};

/// The refusal a check returns when a reused step-9 result disagrees with the walk (test and
/// debug builds, where both run): a bug, never an update's fault.
pub(crate) const STEP9_STALE: Refusal = Refusal::Invariant {
    name: "a reused step-9 result disagrees with the walk",
};

/// The refusal a check returns when an own edit's direct re-checks disagree with the full check
/// (the cross-checking builds, where both run; verify site V15): a bug, never an edit's fault.
pub(crate) const OWN_EDIT_STALE: Refusal = Refusal::Invariant {
    name: "an own edit's direct re-checks disagree with the full check",
};

impl Step9 {
    /// Whether a check of the same runs on `g` with wire size `n` and `credit` would get exactly
    /// this result from its own walk. The graph state must be the one this was computed on (the
    /// walk reads the frontier, the lines, S and m; the apply position fixes the first two, as
    /// every change that adds events takes one). Both walks are metered and stop early only when
    /// their pops pass the bound
    /// `walk_bound(n, d̂, m) + credit`, with the same d̂ on the same state (d̂ is read from the
    /// state, never from the walk). Both bounds differ only in n and credit and rise with n at the
    /// same rate (and saturate at the same ceiling), so if the new bound is at least this one's at
    /// d̂ = 0 it is at least this one's at the state's d̂, and a walk that finished under this bound
    /// finishes under the new one with the same result.
    pub(crate) fn reusable(&self, g: &Graph, n: u64, credit: u64) -> bool {
        if self.at != g.applied
            || self.changes != g.changes
            || !self.stable.iter().eq(g.stable.iter())
        {
            return false;
        }
        let m = g.charge_m();
        match self.path {
            WalkPath::NoWalk => false,
            WalkPath::Floored | WalkPath::Metered => {
                work::walk_bound(n, 0, m).saturating_add(credit)
                    >= work::walk_bound(self.n, 0, m).saturating_add(self.credit)
            }
        }
    }
}

impl Graph {
    /// The fold chain of the content run `r`: the
    /// merge runs of `r`'s agent directly before it in `u`, judged at `r`. The chain is linked merge
    /// -> merge -> `r` on the agent's line. Each merge's lamport is the tail-derived `M + 1 + i` (from
    /// 0), the tail's `M + 1 + k` (k merges), M the greatest READABLE lamport among the chain's and the
    /// tail's external parents (valid because the tail's past holds S, the
    /// per-content-run S check). Under a test-only bug the agent line at
    /// the first merge is read here too, by the tail's closure; by default every merge names its
    /// predecessor (step 7), from the update alone.
    fn check_fold_chain(
        &self,
        r: &DecodedRun,
        merges: &MergesByEnd<'_>,
        view: &View<'_>,
        site: Site,
    ) -> Result<(), Refusal> {
        let find = |start: u64| -> Option<&DecodedRun> { merges.get(&(r.agent, start)).copied() };
        let mut chain: Vec<&DecodedRun> = Vec::new();
        let mut at = r.start;
        while let Some(m) = find(at) {
            chain.push(m);
            at = m.start;
        }
        if chain.is_empty() {
            return Ok(());
        }
        chain.reverse();
        // the chain's links: each merge names the previous one's last event, the tail the last merge's
        for pair in chain.windows(2) {
            if let [a, b] = pair {
                if !b.parents.contains(&RawId::new(a.agent, a.end() - 1)) {
                    return Err(Refusal::AgentLineFork {
                        event: ev(b.first())?,
                        spent: crate::refusal::WorkSpent::ZERO,
                    });
                }
            }
        }
        let last = chain.last().copied().ok_or(Refusal::Invariant {
            name: "an empty fold chain",
        })?;
        if !r.parents.contains(&RawId::new(last.agent, last.end() - 1)) {
            return Err(Refusal::AgentLineFork {
                event: ev(r.first())?,
                spent: crate::refusal::WorkSpent::ZERO,
            });
        }
        // the chain covers its agent's events from the first merge's start up to the tail's (each
        // merge ends where the next one starts): one interval, not a scan of the chain per parent
        let lo = chain.first().map_or(r.start, |m| m.start);
        let in_chain = |p: &RawId| p.agent == r.agent && p.seq >= lo && p.seq < r.start;
        let mut m = 0u64;
        let mut unread = false;
        for run in chain.iter().copied().chain(std::iter::once(r)) {
            for p in run.parents.iter().filter(|p| !in_chain(p)) {
                match view.change_of(*p) {
                    Some(c) => match c.lamport_at(p.seq) {
                        Some(l) => m = m.max(l),
                        None => unread = true,
                    },
                    None => {
                        return Err(Refusal::Invariant {
                            name: "a fold chain's parent outside the view",
                        })
                    }
                }
            }
        }
        // M over READABLE lamports: valid because the tail's past holds S,
        // checked where one was skipped (at the door by the per-content-run S check; at Append by
        // the door's check of an applied update, or for an edit by its parents, the frontier; test
        // builds check it). At Replay the records' stated lamports stand, compared only where M is
        // readable
        if unread {
            if site == Site::Replay {
                return Ok(());
            }
            let holds = if test_build!() {
                view.past_holds_s(&r.parents)
            } else {
                Some(true)
            };
            self.unread_lamport_outside_s(holds, "a fold chain's lamport")?;
        }
        for (i, x) in chain.iter().enumerate() {
            if x.lamport != m.saturating_add(i as u64 + 1) {
                return Err(Refusal::BadLamport {
                    event: ev(x.first())?,
                });
            }
        }
        if r.lamport != m.saturating_add(chain.len() as u64 + 1) {
            return Err(Refusal::BadLamport {
                event: ev(r.first())?,
            });
        }
        if false {
            if let Some(first) = chain.first().filter(|f| f.start > 0) {
                let pred = RawId::new(first.agent, first.start - 1);
                if view.reaches(pred, &r.parents) != Some(true) {
                    return Err(Refusal::AgentLineFork {
                        event: ev(first.first())?,
                        spent: crate::refusal::WorkSpent::ZERO,
                    });
                }
            }
        }
        Ok(())
    }

    /// The per-content-run S check: every
    /// new CONTENT run's external past (its held parents, closed through the in-update runs it descends
    /// from) must hold S, by the floored walk, memoised per distinct external set; else E264 (a relay or
    /// a peer) or E182 (a client). A merge run asks nothing that reads S: its chain ends in a content
    /// run of the same update (NotFollowed), whose past then holds S through the chain. Test builds
    /// print `PER-RUN-MULTI` per update of 2+ new runs and `PER-RUN-REFUSED` per refusal (with what the
    /// old union rule says), for the honest verdict-diff.
    ///
    /// **Metered**: P, the pops of every set's
    /// walk, is charged against its OWN bound `walk_bound(n, Σ L_set, m)`, no K in it (the P
    /// limit bounds the sets per part); the walk is ONE pass for up to
    /// [`super::causal::ONE_PASS_SETS_WIDE`] sets at once (`View::sets_hold_s`;
    /// at P = 64, one pass per update) and stops
    /// the moment P's units pass the bound, `MPCE-E960` (its own `e960_sites` number, 11), nothing
    /// changed. The bound covers the pass without its floor on every consistent graph, so that refusal
    /// doesn't fire on one; P itself can differ between replicas (the floor asks at apply positions), the
    /// answer and the bound never do. A pass past the Σ L_set of
    /// its sets is this walk's bound fault ([`PER_RUN_WALK_BOUND_FAULT`]). Returns the charge, never P: the
    /// passes' S-scale work and the sets' building plus Σ L_set, the same on every replica (`Plan::units` takes it; the
    /// L and B‴ never read it).
    fn per_run_holds_s(
        &self,
        u: &DecodedUpdate,
        order: &[usize],
        admission: Admission,
        counted: Option<&CompactedRefusals>,
    ) -> Result<u64, Refusal> {
        let runs_of: BTreeMap<(u64, u64), (u64, usize)> = order
            .iter()
            .filter_map(|&i| u.runs.get(i).map(|r| ((r.agent, r.start), (r.end(), i))))
            .collect();
        let containing = |p: RawId| -> Option<usize> {
            runs_of
                .range(..=(p.agent, p.seq))
                .next_back()
                .filter(|((a, _), (e, _))| *a == p.agent && p.seq < *e)
                .map(|(_, (_, i))| *i)
        };
        let f = self.frontier();
        let a = self.above_s.len() as u64;
        let m = self.charge_m();
        // each set's bound is the L
        // for that set, L_set = 2·d̂′ + d̂‴ + A_aboveS + |set| from floored terms only; P's own bound
        // walk_bound(n, Σ L_set, m). The sets come first (no walk), then their L, then the passes
        // per new run in order: its first event and, for a content run, its external set (the one
        // set-key function, `set_key.rs`: held here means this replica holds the event)
        let counting = phase_guard!(PrCount);
        let planted = |_: ()| false;
        let dhat_off_by_one = planted(());
        let h_all = order
            .iter()
            .filter_map(|&i| u.runs.get(i))
            .flat_map(|r| r.parents.iter().copied().filter(|p| self.has(*p)))
            .collect::<BTreeSet<RawId>>()
            .len() as u64;
        // per new run (by its index in `u.runs`): its in-update ancestors, est_j (an O(c) upper bound
        // on |set_j|: min(|own| + Σ est(anc), H), exact on a line), its set's `held` (pure_held)
        let mut keys: Vec<RunSet> = Vec::with_capacity(order.len());
        let mut anc_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut est: BTreeMap<usize, u64> = BTreeMap::new();
        for &i in order {
            let Some(r) = u.runs.get(i) else { continue };
            let mut anc: Vec<usize> = r
                .parents
                .iter()
                .filter(|p| !self.has(**p))
                .filter_map(|p| containing(*p))
                .collect();
            anc.sort_unstable();
            anc.dedup();
            let own = r.parents.iter().filter(|p| self.has(**p)).count() as u64;
            let e = anc
                .iter()
                .filter_map(|j| est.get(j))
                .fold(own, |x, y| x.saturating_add(*y))
                .min(h_all);
            est.insert(i, e);
            anc_of.insert(i, anc);
        }
        let sum_est = est.values().fold(0u64, |x, y| x.saturating_add(*y));
        let ph = super::pset::PHasher::new(&self.pset_key);
        let pos: BTreeMap<usize, usize> = order.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        let earlier = |j: usize, i: usize| pos.get(&j) < pos.get(&i);
        let mut readers: BTreeMap<usize, u32> = BTreeMap::new();
        for &i in order {
            for &j in anc_of.get(&i).map_or(&[][..], Vec::as_slice) {
                if earlier(j, i) {
                    *readers.entry(j).or_insert(0) += 1;
                }
            }
        }
        let mut ext: BTreeMap<usize, super::pset::PSet> = BTreeMap::new();
        let mut held_of: BTreeMap<usize, u64> = BTreeMap::new();
        // the distinct sets in first-run order (the update's run order): (set, its first run's index)
        let mut distinct: Vec<FirstSet> = Vec::new();
        let mut known: BTreeMap<super::pset::PSig, Vec<usize>> = BTreeMap::new();
        for &i in order {
            let Some(r) = u.runs.get(i) else { continue };
            let anc = anc_of.get(&i).map_or(&[][..], Vec::as_slice);
            let js: Vec<usize> = anc.iter().copied().filter(|j| earlier(*j, i)).collect();
            let own: Vec<RawId> = r.parents.iter().copied().filter(|p| self.has(*p)).collect();
            let mut agents: Vec<u64> = own.iter().map(|p| p.agent).collect();
            agents.dedup();
            // the one ancestor's held and its tops on this run's own agents, read before its set
            // is taken
            let one: Option<OneAncestor> = match anc {
                [j] => match (held_of.get(j), ext.get(j)) {
                    (Some(&hj), Some(sj)) => {
                        Some((hj, agents.iter().map(|a| sj.top_in(*a)).collect()))
                    }
                    _ => None,
                },
                _ => None,
            };
            let base = js
                .iter()
                .copied()
                .max_by_key(|j| ext.get(j).map_or(0, super::pset::PSet::len));
            let mut e = super::pset::PSet::default();
            for &j in &js {
                let last = readers.get_mut(&j).is_some_and(|c| {
                    *c -= 1;
                    *c == 0
                });
                if Some(j) == base {
                    let taken = if last {
                        ext.remove(&j)
                    } else {
                        ext.get(&j).cloned()
                    };
                    e = taken.unwrap_or_default();
                }
            }
            for &j in js.iter().filter(|j| Some(**j) != base) {
                if let Some(other) = ext.get(&j) {
                    e.union_with(&ph, other);
                }
                if readers.get(&j) == Some(&0) {
                    ext.remove(&j);
                }
            }
            for &p in &own {
                e.insert(&ph, p);
            }
            let held = match one {
                Some((hj, before)) => {
                    let mut h = hj;
                    for (a, before) in agents.iter().zip(before) {
                        let after = e.top_in(*a);
                        let after = if dhat_off_by_one {
                            after.saturating_sub(1)
                        } else {
                            after
                        };
                        if after > before {
                            h = h
                                .saturating_sub(self.pure_held_on(*a, before, true))
                                .saturating_add(self.pure_held_on(*a, after, true));
                        }
                    }
                    h
                }
                None => self.pure_held_floored_set(&e),
            };
            held_of.insert(i, held);
            bench_count!(PerRunSetElems, e.len());
            if r.merge {
                keys.push((r.first(), None));
            } else {
                let same = |k: &usize| distinct.get(*k).is_some_and(|d| d.0.same(&e));
                let found = known
                    .get(&e.sig())
                    .and_then(|v| v.iter().copied().find(same));
                let k = match found {
                    Some(k) => k,
                    None => {
                        distinct.push((e.clone(), i));
                        known.entry(e.sig()).or_default().push(distinct.len() - 1);
                        distinct.len() - 1
                    }
                };
                keys.push((r.first(), Some(k)));
            }
            if readers.get(&i).copied().unwrap_or(0) > 0 {
                ext.insert(i, e);
            }
        }
        // the distinct sets materialized (at most P per part; the walk reads them as slices)
        let distinct: Vec<DistinctSet> = distinct
            .into_iter()
            .map(|(set, i)| (set.to_vec(), i))
            .collect();
        // L per distinct set from its first run's held: every set's, so the bound is fixed up front
        let l_of: BTreeMap<Vec<RawId>, u64> = distinct
            .iter()
            .map(|(b, i)| {
                let held = held_of
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| self.pure_held_floored(b));
                let (dp, dh) = self.d_hat_pair_from_held(held);
                (
                    b.clone(),
                    super::stable::logical_cost(dp, dh, a, b.len() as u64),
                )
            })
            .collect();
        drop(counting);
        let sum_l = l_of.values().fold(0u64, |x, l| x.saturating_add(*l));
        // the passes' S-scale work: each pass seeds f and settles
        // S's maximal events beside the queue, neither a pop: (|f| + |S_max|) per pass; and the sets'
        // building, Σ est. Floored counts the same on every replica at one S, charged
        // up front (Plan.units and the meter's spent) and in site 11's bound, so a refusal never costs
        // more than it was charged
        let width = super::causal::pass_width();
        let passes = distinct.len().div_ceil(width) as u64;
        let s_scale =
            passes.saturating_mul((f.len() as u64).saturating_add(self.stable.len() as u64));
        let pre = s_scale.saturating_add(sum_est);
        // site 11: walk_bound(n,
        // Σ L_set + passes · (|f| + |S_max|) + Σ est, m), no K baked in
        let bound = work::walk_bound(u.wire_bytes, sum_l.saturating_add(pre), m);
        // a test-only bug: the pass's bound read as 0, so a pass with
        // any pop is the bound fault, typed
        let hole_at = |l: u64| {
            if false {
                0
            } else {
                l
            }
        };
        let mut p = pre;
        count!(CountPrCharged, work::walk_units(p, m));
        if work::walk_units(p, m) > bound {
            if let Some(c) = counted {
                c.walk_over_budget();
            }
            return Err(Refusal::Budget {
                needed: work::walk_units(p, m),
                spent: crate::refusal::WorkSpent::ZERO,
            });
        }
        // the decisions, in first-run order, in passes of `width` (one pass at P = 64 with the wide
        // default), metered on what P already spent, with the EARLY STOP: the first lacking set
        // names the update's first run whose set lacks S.
        let mut lacks: Option<Vec<RawId>> = None;
        let mut pending: Vec<Vec<RawId>> = Vec::new();
        let mut idx = 0usize;
        loop {
            let next = distinct.get(idx);
            if let Some((set, _)) = next {
                idx += 1;
                pending.push(set.clone());
                if pending.len() < width {
                    continue;
                }
            }
            if pending.is_empty() {
                break;
            }
            let chunk = std::mem::take(&mut pending);
            let spent = p;
            let over = |pops: u64| work::walk_units(spent.saturating_add(pops), m) > bound;
            let outside = Refusal::Invariant {
                name: "a per-run S set outside the view",
            };
            match View::of(self)
                .sets_hold_s(&f, &chunk, &over)
                .ok_or(outside)?
            {
                SetsWalk::OverBudget { pops } => {
                    count!(CountPrCharged, work::walk_units(pops, m));
                    bench_count!(SetsHoldS, pops);
                    p = spent.saturating_add(pops);
                    if let Some(c) = counted {
                        c.walk_over_budget();
                    }
                    return Err(Refusal::Budget {
                        needed: work::walk_units(p, m),
                        spent: crate::refusal::WorkSpent::ZERO,
                    });
                }
                SetsWalk::Done { holds, pops } => {
                    count!(CountPrCharged, work::walk_units(pops, m));
                    bench_count!(SetsHoldS, pops);
                    p = spent.saturating_add(pops);
                    let l_chunk = chunk
                        .iter()
                        .filter_map(|b| l_of.get(b))
                        .fold(0u64, |x, l| x.saturating_add(*l));
                    if pops > hole_at(l_chunk) {
                        // (test-only check removed)
                        if let Some(c) = counted {
                            c.add_walk_pops(pops);
                        }
                        return Err(bound_fault(HoleAt::PerRunStableWalk));
                    }
                    if let Some(at) = holds.iter().position(|h| !h) {
                        lacks = chunk.get(at).cloned();
                        break;
                    }
                }
            }
            if next.is_none() && pending.is_empty() {
                break;
            }
        }
        // the first run (update order) whose set lacks S
        let refused: Option<RawId> = lacks.and_then(|l| {
            let at = distinct.iter().position(|(d, _)| *d == l);
            keys.iter()
                .find(|(_, k)| at.is_some() && *k == at)
                .map(|(first, _)| *first)
        });
        // the charge (`Plan::units`): the questions' own cost, pre + Σ L_set, never P: P follows the floor,
        // which asks at apply positions, so it differs between replicas that hold one document (a
        // compacting twin, another apply order); Σ L_set is from floored terms only, the same on every
        // replica at one S, and at least the plain pass's pops (the bound fault above). A test-only bug
        // charges P again (the plant below)
        let charged = if false { p } else { pre.saturating_add(sum_l) };
        let Some(_first) = refused else {
            return Ok(charged);
        };
        if let Some(c) = counted {
            c.count(admission, false);
        }
        Err(match admission {
            Admission::Client { .. } => Refusal::BaseTooOld {
                runs_behind: 1,
                spent: crate::refusal::WorkSpent::ZERO,
            },
            Admission::Relay | Admission::Peer => Refusal::BelowStable {
                event: ev(self
                    .stable
                    .iter()
                    .next()
                    .copied()
                    .ok_or(Refusal::Invariant { name: "an empty S" })?)?,
                spent: crate::refusal::WorkSpent::ZERO,
            },
        })
    }
}

impl Graph {
    /// An update's base for step 9 and [`Graph::d_hat`]: the parents of its new runs `runs` that
    /// the graph holds, sorted (a parent inside the update is not held yet). The agent's previous
    /// event is in its run's past (step 7), so it adds nothing here.
    pub(crate) fn base_of<'r>(&self, runs: impl Iterator<Item = &'r DecodedRun>) -> Vec<RawId> {
        let mut b: BTreeSet<RawId> = BTreeSet::new();
        for r in runs {
            b.extend(r.parents.iter().copied().filter(|p| self.has(*p)));
        }
        b.into_iter().collect()
    }
}

impl Plan {
    /// Whether the update adds nothing.
    pub(crate) fn is_noop(&self) -> bool {
        self.order.is_empty()
    }
}

/// A refusal naming an event. Agents in the graph are checked valid before an event is
/// named, so the conversion only fails on a bug.
fn ev(id: RawId) -> Result<crate::EventId, Refusal> {
    crate::bridge::event_id(id)
}

fn agent_id(a: u64) -> Result<AgentId, Refusal> {
    AgentId::new(a).ok_or(Refusal::Invariant {
        name: "graph agent out of range",
    })
}

impl Graph {
    /// A record's RAW walk (`pops`) past its ceiling while its logical cost L is within it: the
    /// store's side of step 9's bound fault. The
    /// ceilings (the append test's, a write check's, a load's) judge L, and the raw pops of
    /// a consistent graph are ≤ 2·(d̂‴ + A_aboveS) ≤ L, so no honest record reaches this: typed
    /// [`WALK_BOUND_EXCEEDED`] (MPCE-E990), never a cost verdict. The caller counts it where a meter
    /// exists (`Doc`'s append test; a load that fails has none). Test builds panic unless one of
    /// these, by name, made it: two test-only bugs (one is `dhat_undercount`), or the walk mutants
    /// that descend below S
    /// (`WalkIgnoresStable`, `RelayWalksBelowStable`), whose pops a floored bound doesn't cover.
    pub(crate) fn record_walk_bound_fault(&self, pops: u64, ceiling: u64, at: &str) -> Refusal {
        let _ = (pops, ceiling, at);
        bound_fault(HoleAt::RecordCeiling)
    }

    /// [`UNREAD_LAMPORT_OUTSIDE_S`] at `at`, given whether the run's past holds S (`holds`,
    /// [`View::past_holds_s`]): `Ok` when it does. Otherwise typed in release and a panic in test
    /// builds, unless an old-door mutant (tests only) made it.
    pub(crate) fn unread_lamport_outside_s(
        &self,
        holds: Option<bool>,
        at: &str,
    ) -> Result<(), Refusal> {
        if holds == Some(true) {
            return Ok(());
        }
        let _ = at;
        Err(Refusal::Invariant {
            name: UNREAD_LAMPORT_OUTSIDE_S,
        })
    }

    /// Check `u` under `admission`. Nothing changes.
    pub(crate) fn check(&self, u: &DecodedUpdate, admission: Admission) -> Result<Plan, Refusal> {
        self.check_steps(
            u,
            &CheckCtx {
                admission,
                credit: 0,
                skip_line: false,
                reuse: None,
                settled: &SettledDigests::new(),
                site: Site::Door,
                counted: None,
                limits: None,
                own: false,
            },
        )
    }

    /// [`Graph::check`] with `credit` work units the d walk may spend beyond its walk
    /// bound: a store load's unspent budget from the records before this one (the load is
    /// metered as a whole, against the bytes read so far). The update's own `units` and charges
    /// are unchanged.
    pub(crate) fn check_with_credit(
        &self,
        u: &DecodedUpdate,
        admission: Admission,
        credit: u64,
    ) -> Result<Plan, Refusal> {
        self.check_steps(
            u,
            &CheckCtx {
                admission,
                credit,
                skip_line: false,
                reuse: None,
                settled: &SettledDigests::new(),
                site: Site::Door,
                counted: None,
                limits: None,
                own: false,
            },
        )
    }

    /// [`Graph::check_with_credit`] from the store: its own appends and a load's replay, which the
    /// resident cap never refuses (step 8).
    pub(crate) fn check_with_credit_at(
        &self,
        u: &DecodedUpdate,
        admission: Admission,
        credit: u64,
        site: Site,
    ) -> Result<Plan, Refusal> {
        self.check_steps(
            u,
            &CheckCtx {
                admission,
                credit,
                skip_line: false,
                reuse: None,
                settled: &SettledDigests::new(),
                site,
                counted: None,
                limits: None,
                own: false,
            },
        )
    }

    /// [`Graph::check`] at the door (`Doc::check_update`, `Doc::apply`), with the digests owed by the
    /// changes `u` resends, recomputed by the store (`Store::owed_digests`), and the document's
    /// counters a refusal on compacted history is counted in. A resend of an owed change
    /// with none here is `MPCE-E569`.
    pub(crate) fn check_settled(
        &self,
        u: &DecodedUpdate,
        admission: Admission,
        settled: &SettledDigests,
        counted: &CompactedRefusals,
    ) -> Result<Plan, Refusal> {
        self.check_steps(
            u,
            &CheckCtx {
                admission,
                credit: 0,
                skip_line: false,
                reuse: None,
                settled,
                site: Site::Door,
                counted: Some(counted),
                limits: None,
                own: false,
            },
        )
    }

    /// [`Graph::check_settled`] with the update-only limits run between the structural steps and
    /// the first S-dependent check: the door's order is structure, then the
    /// update-only limits (E997), then the S-dependent checks (E264 / E182), then the budget walks
    /// (E960).
    pub(crate) fn check_settled_limited(
        &self,
        u: &DecodedUpdate,
        admission: Admission,
        settled: &SettledDigests,
        counted: &CompactedRefusals,
        limits: &dyn Fn() -> Result<(), Refusal>,
    ) -> Result<Plan, Refusal> {
        self.check_steps(
            u,
            &CheckCtx {
                admission,
                credit: 0,
                skip_line: false,
                reuse: None,
                settled,
                site: Site::Door,
                counted: Some(counted),
                limits: Some(limits),
                own: false,
            },
        )
    }

    /// [`Graph::check_with_credit`] for runs whose lamports and agent lines were checked
    /// against this same graph state (`Engine::apply`'s record of the update its token checked):
    /// step 7 is not run again. Every other step runs, so the order, the units, the walk and the
    /// debits (the meter) are what the full check computes.
    ///
    /// `step9`: the token's step-9 result. When [`Step9::reusable`] says this check's walk would
    /// get the same, it is taken instead of walking (the units are still computed from this
    /// update's own size). Test and debug builds walk anyway and refuse
    /// with [`STEP9_STALE`] if the two differ.
    pub(crate) fn check_line_checked(
        &self,
        u: &DecodedUpdate,
        admission: Admission,
        credit: u64,
        step9: Option<&Step9>,
        site: Site,
    ) -> Result<Plan, Refusal> {
        let skip = !shortcuts_checked!();
        self.check_steps(
            u,
            &CheckCtx {
                admission,
                credit,
                skip_line: skip,
                reuse: step9,
                settled: &SettledDigests::new(),
                site,
                counted: None,
                limits: None,
                own: false,
            },
        )
    }

    /// The store's check of this engine's OWN edit (verify site V15): no trusted path, every check
    /// kept, as in [`Graph::check_line_checked`]. When the edit is one run built on this graph's
    /// frontier
    /// ([`Graph::own_edit_facts`]: its parents ARE the frontier, its first seq is its agent's next
    /// and its lamport is one past its parents' highest), three steps take direct re-checks: step
    /// 6's order is the one run's; step 7's lamport and line checks are those facts; step 9's walk
    /// from the frontier to a base equal to it finds nothing (d = 0, no pop: `View::walk` seeds
    /// each event of the frontier with both flags at push, so nothing is ever open). Steps 1-5, 8,
    /// the d-hat terms, the verdict, the units and the charge are computed as ever. The
    /// cross-checking builds (test, debug, `unstable-verify-shortcuts`) run the full steps too and
    /// refuse with [`OWN_EDIT_STALE`] on any difference, panicking `[V15]` under
    /// `unstable-verify-shortcuts`. When the facts don't hold, the full check runs (it refuses a
    /// record a builder bug made wrong).
    pub(crate) fn check_own_edit(
        &self,
        u: &DecodedUpdate,
        admission: Admission,
        credit: u64,
        site: Site,
    ) -> Result<Plan, Refusal> {
        self.check_steps(
            u,
            &CheckCtx {
                admission,
                credit,
                skip_line: false,
                reuse: None,
                settled: &SettledDigests::new(),
                site,
                counted: None,
                limits: None,
                own: true,
            },
        )
    }

    /// Whether `u` is one run built on this graph's frontier: its parents are the frontier, its
    /// first seq is its agent's next and its lamport is one past the highest of its parents' (0
    /// with none). Allocation-free.
    pub(crate) fn own_edit_facts(&self, u: &DecodedUpdate) -> bool {
        let [r] = u.runs.as_slice() else {
            return false;
        };
        if !r.parents.iter().eq(self.frontier.iter()) || self.next_seq(r.agent) != r.start {
            return false;
        }
        let mut want = 0u64;
        for p in &r.parents {
            match self.lamport_of(*p) {
                Some(l) => want = want.max(l.saturating_add(1)),
                None => return false,
            }
        }
        // planted (tests only, never shipped): the builder's wrong lamport is taken as right here
        if false {
            return true;
        }
        r.lamport == want
    }

    /// The checks in order; `skip_line`: step 7 is not run (see [`Graph::check_line_checked`]);
    /// `reuse`: a step-9 result to take if it is reusable here.
    fn check_steps(&self, u: &DecodedUpdate, cx: &CheckCtx<'_>) -> Result<Plan, Refusal> {
        let CheckCtx {
            admission,
            credit,
            skip_line,
            reuse,
            settled,
            site,
            counted,
            limits,
            own,
        } = *cx;
        // outside test builds, nothing is planted
        macro_rules! mutant {
            ($m:ident) => {{
                let on = false;
                on
            }};
        }
        // outside test builds, no check is skipped (a plain `false`, no `cfg` inside a check)
        #[cfg(feature = "unstable-verify-shortcuts")]
        macro_rules! check_skipped {
            ($($t:tt)*) => {
                false
            };
        }
        // V15: an own edit's direct re-checks disagree with the full steps, a bug, never an
        // edit's fault: `unstable-verify-shortcuts` panics (unless its plant's check is skipped),
        // every build refuses with OWN_EDIT_STALE
        #[cfg(feature = "unstable-verify-shortcuts")]
        macro_rules! own_edit_disagreed {
            () => {{
                let skip = check_skipped!(own_facts);
                if !skip {
                    shortcut_disagreed!("V15");
                }
                return Err(OWN_EDIT_STALE);
            }};
        }
        // elsewhere the refusal alone
        #[cfg(not(feature = "unstable-verify-shortcuts"))]
        macro_rules! own_edit_disagreed {
            () => {
                return Err(OWN_EDIT_STALE)
            };
        }
        // 1. each run alone
        ran(site, 1);
        let solo = phase_guard!(GcSolo);
        for r in &u.runs {
            if !valid_agent(r.agent) || r.parents.iter().any(|p| !valid_agent(p.agent)) {
                return Err(Refusal::BadAgent);
            }
            if r.len == 0 {
                return Err(Refusal::Invariant {
                    name: "decoded run of length 0",
                });
            }
            if !r.parents.windows(2).all(|w| matches!(w, [a, b] if a < b)) {
                return Err(Refusal::Invariant {
                    name: "decoded parents not strictly ascending",
                });
            }
            let last = r.len - 1; // len ≥ 1
            let ok = |v: u64| v.checked_add(last).is_some_and(|x| x <= COUNTER_MAX);
            if !ok(r.start) || !ok(r.lamport) || r.parents.iter().any(|p| p.seq > COUNTER_MAX) {
                return Err(Refusal::CounterOverflow);
            }
            if r.provenance {
                return Err(Refusal::ClientProvenance {
                    event: ev(r.first())?,
                });
            }
            // MPCE-E1000: at most one parent on any one agent's
            // line (its line is causal, so a second is below the first and names nothing more).
            // Read from the run alone, S-free; it makes the causal-past walk's |E| + 2W provable.
            if own_line_rule(site) && two_on_one_line(&r.parents) {
                return Err(Refusal::OwnLineParents {
                    event: ev(r.first())?,
                    spent: crate::refusal::WorkSpent::ZERO,
                });
            }
        }
        // 2. runs against each other
        ran(site, 2);
        let mut sorted: Vec<usize> = (0..u.runs.len()).collect();
        sorted.sort_by_key(|&i| u.runs.get(i).map(|r| (r.agent, r.start)));
        if !mutant!(SkipOverlap) {
            for w in sorted.windows(2) {
                if let [i, j] = w {
                    if let (Some(a), Some(b)) = (u.runs.get(*i), u.runs.get(*j)) {
                        if a.agent == b.agent && b.start < a.end() {
                            return Err(Refusal::OverlappingRanges { at: ev(b.first())? });
                        }
                    }
                }
            }
        }
        // 3. runs against the graph
        ran(site, 3);
        let mut new: Vec<usize> = Vec::new();
        for &i in &sorted {
            let Some(r) = u.runs.get(i) else { continue };
            let next = self.judged_next_seq(r.agent);
            if r.start >= next {
                new.push(i);
                continue;
            }
            // the resend below S: a run wholly below the agent's cut
            // (`Graph::below_s_cut`: S's mark, or the end of a held change S cuts inside) is held on
            // every replica, whatever its structure, content or boundaries: no compare, no
            // refusal, a no-op. E176 is defined above S only. The door trims a run's below-S head
            // before this check (`crate::below_s`), so at the door no run reaches here across the cut
            if r.end() <= self.below_s_cut(r.agent) {
                continue;
            }
            if r.end() > next {
                return Err(Refusal::OverlappingRanges {
                    at: ev(RawId::new(r.agent, next))?,
                });
            }
            let base = self.compacted_next(r.agent);
            if r.start < base {
                return Err(Refusal::OverlappingRanges {
                    at: ev(RawId::new(r.agent, base))?,
                });
            }
            let known = self.agents.get(&r.agent).and_then(|l| l.entry_at(r.start));
            let Some(e) = known.filter(|e| e.len == r.len) else {
                return Err(Refusal::OverlappingRanges { at: ev(r.first())? });
            };
            let same_structure = mutant!(StructureSkipsRecompute)
                || (e.lamport == r.lamport && e.parents == r.parents);
            let same_content = match e.content {
                // (a run with no payload is a caller's bug: the engine makes one for every held run)
                ContentDigest::Known(_) | ContentDigest::Owed
                    if r.payload.is_none() && !r.purged =>
                {
                    return Err(Refusal::Invariant {
                        name: "a resend with no payload",
                    })
                }
                ContentDigest::Known(d) => {
                    mutant!(SkipDigest) || r.purged || d == content_digest_keyed(&self.keyed, r)
                }
                ContentDigest::Erased => true,
                ContentDigest::Owed if r.purged || mutant!(SkipOwedDigest) => true,
                // from the store, by the caller; never a silent pass
                ContentDigest::Owed => match settled.get(&(r.agent, r.start)) {
                    Some(Some(d)) => *d == content_digest_keyed(&self.keyed, r),
                    Some(None) => true,
                    None => return Err(Refusal::RecheckNeedsCheck),
                },
            };
            if !same_structure || !same_content {
                return Err(Refusal::Equivocation {
                    event: ev(r.first())?,
                });
            }
        }
        // 4. authorship
        ran(site, 4);
        if let Admission::Client { agent } = admission {
            if !mutant!(SkipAuthorship) {
                if let Some(r) = new
                    .iter()
                    .filter_map(|&i| u.runs.get(i))
                    .find(|r| r.agent != agent.get())
                {
                    return Err(Refusal::ForeignAgent {
                        allowed: agent,
                        found: agent_id(r.agent)?,
                    });
                }
            }
        }
        // 5. contiguity (`new` is sorted by agent, then start)
        ran(site, 5);
        let mut expect: Option<(u64, u64)> = None;
        for r in new.iter().filter_map(|&i| u.runs.get(i)) {
            let want = match expect {
                Some((a, e)) if a == r.agent => e,
                _ => self.judged_next_seq(r.agent),
            };
            if r.start != want {
                return Err(Refusal::MissingDeps {
                    missing: ev(RawId::new(r.agent, want))?,
                });
            }
            expect = Some((r.agent, r.end()));
        }
        drop(solo);
        // 6. parents, then the causal order (Kahn's algorithm, smallest (agent, start) first)
        ran(site, 6);
        let order_phase = phase_guard!(GcOrder);
        // `new` is sorted by (agent, start): the new run holding `p` by binary search
        let key_of = |i: usize| {
            u.runs
                .get(i)
                .map_or((u64::MAX, u64::MAX), |r| (r.agent, r.start))
        };
        let cross_check = shortcuts_checked!();
        // an own edit's direct re-checks ([`Graph::check_own_edit`]): taken in release builds; in
        // the cross-checking builds the full steps run and are compared with them (V15)
        let asked = own && site == Site::Append;
        let own = asked && self.own_edit_facts(u);
        let own_direct = own && !cross_check;
        // the token's order (`Step9::order`, by key) for the same runs on the same state: taken when
        // it names exactly the new runs (Kahn's order is a function of the new runs and their
        // parents alone, so the same runs give the same order)
        let reused_order: Option<Vec<usize>> = reuse
            .filter(|s| s.at == self.applied && s.changes == self.changes)
            .and_then(|s| {
                let mut o = Vec::with_capacity(s.order.len());
                for (rank, k) in s.order.iter().enumerate() {
                    let j = new.binary_search_by_key(k, |&i| key_of(i)).ok()?;
                    let j = if mutant!(Step6MapsByRank) { rank } else { j };
                    o.push(*new.get(j)?);
                }
                (o.len() == new.len()).then_some(o)
            });
        // outside test builds, step 6's own order
        macro_rules! step6_by_listing {
            () => {
                false
            };
        }
        let full_order = || -> Result<Vec<usize>, Refusal> {
            let containing = |p: RawId| -> Option<usize> {
                let k = new.partition_point(|&i| key_of(i) <= (p.agent, p.seq));
                let &i = new.get(k.checked_sub(1)?)?;
                let r = u.runs.get(i)?;
                (r.agent == p.agent && p.seq < r.end()).then_some(i)
            };
            // positions in `new` (sorted by (agent, start): the ready set's order), each new run's
            // distinct dependencies as edges (dependency, dependent), grouped by dependency
            let mut pos = vec![usize::MAX; u.runs.len()];
            for (k, &i) in new.iter().enumerate() {
                if let Some(p) = pos.get_mut(i) {
                    *p = k;
                }
            }
            let mut edges: Vec<(usize, usize)> = Vec::new();
            let mut left: Vec<usize> = vec![0; new.len()];
            let mut d: Vec<usize> = Vec::new();
            for (k, &i) in new.iter().enumerate() {
                let Some(r) = u.runs.get(i) else { continue };
                d.clear();
                for p in &r.parents {
                    if self.has(*p) {
                        if false
                            && self.compacted(*p)
                            && self.lamport_of(*p).is_none()
                            && !(matches!(admission, Admission::Relay | Admission::Peer)
                                && plant_off!(self.plants, SkipBelowCompactedParent))
                        {
                            if let Some(c) = counted {
                                c.count(admission, false);
                            }
                            return Err(match admission {
                                Admission::Client { .. } => Refusal::BaseTooOld {
                                    runs_behind: 1,
                                    spent: crate::refusal::WorkSpent::ZERO,
                                },
                                Admission::Relay | Admission::Peer => Refusal::BelowStable {
                                    event: ev(*p)?,
                                    spent: crate::refusal::WorkSpent::ZERO,
                                },
                            });
                        }
                        continue;
                    }
                    match containing(*p) {
                        Some(j) => d.push(pos.get(j).copied().unwrap_or(usize::MAX)),
                        None if mutant!(SkipMissingParent) => {}
                        None => return Err(Refusal::MissingDeps { missing: ev(*p)? }),
                    }
                }
                // the agent's previous run in this update (contiguity made it the one before)
                if r.start > 0 {
                    if let Some(j) = containing(RawId::new(r.agent, r.start - 1)) {
                        d.push(pos.get(j).copied().unwrap_or(usize::MAX));
                    }
                }
                d.sort_unstable();
                d.dedup();
                if let Some(n) = left.get_mut(k) {
                    *n = d.len();
                }
                edges.extend(d.iter().map(|&j| (j, k)));
            }
            edges.sort_unstable();
            // Kahn's algorithm, smallest (agent, start) first: positions in `new` are in that
            // order.
            let by_listing = step6_by_listing!();
            let rank = |k: usize| {
                if by_listing {
                    new.get(k).copied().unwrap_or(k)
                } else {
                    k
                }
            };
            let mut ready: BTreeSet<(usize, usize)> = left
                .iter()
                .enumerate()
                .filter(|(_, n)| **n == 0)
                .map(|(k, _)| (rank(k), k))
                .collect();
            let mut order: Vec<usize> = Vec::with_capacity(new.len());
            let mut done = vec![false; new.len()];
            while let Some((_, k)) = ready.pop_first() {
                if let (Some(&i), Some(x)) = (new.get(k), done.get_mut(k)) {
                    order.push(i);
                    *x = true;
                }
                let from = edges.partition_point(|e| e.0 < k);
                for &(_, m) in edges
                    .get(from..)
                    .unwrap_or(&[])
                    .iter()
                    .take_while(|e| e.0 == k)
                {
                    if let Some(n) = left.get_mut(m) {
                        *n = n.saturating_sub(1);
                        if *n == 0 {
                            ready.insert((rank(m), m));
                        }
                    }
                }
            }
            if order.len() < new.len() {
                if !mutant!(SkipCycleCheck) {
                    return Err(Refusal::Cycle);
                }
                // the rest in (agent, start) order
                order.extend(new.iter().zip(&done).filter(|(_, x)| !**x).map(|(&i, _)| i));
            }
            Ok(order)
        };
        let order: Vec<usize> = match reused_order {
            _ if own_direct && new.len() == 1 => new.clone(),
            Some(o) if !cross_check => o,
            _ => {
                let full = full_order();
                // V15: the own edit's one-run order is the full sort's
                if own && new.len() == 1 {
                    // (test-only check removed)
                    if !matches!(&full, Ok(o) if *o == new) {
                        own_edit_disagreed!();
                    }
                }
                let full = full?;
                if let Some(o) = &reused_order {
                    bench_count!(
                        CheckStep6Reorder,
                        new.iter()
                            .filter_map(|&i| u.runs.get(i))
                            .map(|r| 1 + r.parents.len())
                            .sum::<usize>()
                    );
                    if *o != full {
                        // unstable-verify-shortcuts: the reused order disagreeing with the full
                        // sort is an engine bug, never an honest input: it panics
                        #[cfg(feature = "unstable-verify-shortcuts")]
                        {
                            let skip = check_skipped!(Step6MapsByRank);
                            if !skip {
                                shortcut_disagreed!("V01");
                            }
                        }
                        return Err(STEP6_STALE);
                    }
                }
                full
            }
        };
        drop(order_phase);
        // the per-content-run S check: each content run's own past, closed
        // through its in-update ancestors, must hold this replica's S. A test-only bug
        // leaves it to the union base (step 9), with step 6's deep-parent refusal
        // (a row showing an older catcher alone plants it off: `Plant::PerRunCheckOff`, tests only)
        // the update-only limits first: S-free and the cheapest, so a
        // hostile update failing both gets E997 at every S, never an S-dependent code first
        if let Some(limits) = limits {
            limits()?;
        }
        let per_run_pops = if !false
            && site == Site::Door
            && !self.stable.is_empty()
            && !plant_off!(self.plants, PerRunCheckOff)
        {
            self.per_run_holds_s(u, &order, admission, counted)?
        } else {
            0
        };
        // 7. lamport and the agent's own line, in causal order, over graph + checked runs
        let line = phase_guard!(GcLine);
        let mut view = View::of(self);
        let mut hits = FastPathHits::default();
        // the agent-line check's cheap exact case: a run whose past holds the predecessor's whole
        // state (`Head`; a catch-up of consecutive changes takes it for every run)
        let mut head = Head::new(self);
        let skip_line = skip_line || own_direct;
        let line_order: &[usize] = if skip_line { &[] } else { &order };
        if !skip_line {
            ran(site, 7);
        }
        // the run taken just before, `(agent, start, end, lamport)`: a run built on its last event
        // alone (one replica's consecutive changes: every run of a catch-up) has its lamport and
        // its predecessor's place from it, with no lookup
        let mut prev: Option<(u64, u64, u64, u64)> = None;
        // the lamport from the parents' READABLE lamports, and whether one was unreadable (a parent
        // compacted below its prefix's kept changes): the max skips it,
        // valid only when the run's past holds S (below, by site)
        let full_lamport =
            |view: &View<'_>, r: &super::DecodedRun| -> Result<(u64, bool), Refusal> {
                let mut expected = 0u64;
                let mut unread = false;
                for p in &r.parents {
                    count!(CountLineParents, 1);
                    let c = view.change_of(*p);
                    let c = c.ok_or(Refusal::Invariant {
                        name: "parent outside the view",
                    })?;
                    match c.lamport_at(p.seq) {
                        // l ≤ 2^53 − 1 by the counter check, so + 1 can't overflow
                        Some(l) => expected = expected.max(l.saturating_add(1)),
                        None => unread = true,
                    }
                }
                Ok((expected, unread))
            };
        // a decision that skipped an unreadable lamport stands only when the run's past holds S: at
        // the door, established by the per-content-run S check above; at Append, by the door's
        // check of an applied update or, for an edit, by its parents (the frontier); test builds
        // check both. At Replay it is checked (`past_holds_s`)
        let unread_ok = |view: &View<'_>, parents: &[RawId], at: &str| -> Result<(), Refusal> {
            let holds = if site == Site::Replay || test_build!() {
                view.past_holds_s(parents)
            } else {
                Some(true)
            };
            self.unread_lamport_outside_s(holds, at)
        };
        let own_starts: BTreeSet<(u64, u64)> = u.runs.iter().map(|x| (x.agent, x.start)).collect();
        // the update's merge runs by (agent, end), the first of each in the update's order: what a
        // fold chain's walk looks up (`check_fold_chain`), built once per update
        let mut merges: MergesByEnd<'_> = BTreeMap::new();
        for x in u.runs.iter().filter(|x| x.merge) {
            merges.entry((x.agent, x.end())).or_insert(x);
        }
        // step 7 over the runs in order; its refusal is kept to compare with an own edit's facts
        // (the closure's type is the binding's, so its body reads as a plain block)
        let lined: Result<(), Refusal> = line_order.iter().try_for_each(|&i| {
            let Some(r) = u.runs.get(i) else {
                return Ok(());
            };
            let run_past = phase!(
                GlTake,
                head.take(self, r.agent, r.start, r.end(), &r.parents)
            );
            // a merge run is judged at its chain's content tail
            // (`check_fold_chain`); a test-only bug judges it here, alone
            if !false {
                if r.merge {
                    // from the update alone, S-free: a merge names its predecessor on the agent's line
                    // (E195), and its own agent's next run is in the update (the chain ends in that agent's
                    // content run, so the chain rule always sees it). A test-only bug reads
                    // the line at the tail instead
                    if !false {
                        if r.start > 0
                            && !r.parents.contains(&RawId::new(r.agent, r.start - 1))
                            && !plant_off!(self.plants, MergeLineOff)
                        {
                            return Err(Refusal::AgentLineFork {
                                event: ev(r.first())?,
                                spent: crate::refusal::WorkSpent::ZERO,
                            });
                        }
                        if !own_starts.contains(&(r.agent, r.end()))
                            && !plant_off!(self.plants, MergeNotFollowedOff)
                        {
                            return Err(Refusal::MergeNotAFold {
                                event: ev(r.first())?,
                                why: crate::refusal::NotAFold::NotFollowed,
                                spent: crate::refusal::WorkSpent::ZERO,
                            });
                        }
                    }
                    // a merge run asks nothing that reads S: its lamport and agent line are the tail's check
                    phase!(GlPending, view.pending.insert((r.agent, r.start), r));
                    prev = Some((r.agent, r.start, r.end(), r.lamport));
                    return Ok(());
                }
                let chain = self.check_fold_chain(r, &merges, &view, site);
                chain?;
            }
            let lam = phase_guard!(GlLamport);
            // the fast case: its only parent is the previous run's last event
            let on_prev = prev.filter(|(a, _, e, _)| {
                r.parents.len() == 1
                    && r.parents.first() == Some(&RawId::new(*a, e.saturating_sub(1)))
            });
            let expected = match on_prev {
                Some((_, s, e, l)) => {
                    hits.line_fast += 1;
                    let fast = l
                        .saturating_add(e.saturating_sub(1).saturating_sub(s))
                        .saturating_add(1);
                    // it is what the parents' lookups give (test and debug builds)
                    if shortcuts_checked!() {
                        bench_count!(CheckFastLamport, r.parents.len());
                        assert_eq!(
                            Ok((fast, false)),
                            full_lamport(&view, r),
                            "the step-7 fast lamport disagrees with the parents'"
                        );
                    }
                    fast
                }
                None => match full_lamport(&view, r)? {
                    (e, false) => e,
                    // Replay: the record's stated lamport, MAC'd in the store, stands;
                    // compared only where the derived one is readable
                    (_, true) if site == Site::Replay => r.lamport,
                    (e, true) => {
                        unread_ok(&view, &r.parents, "step 7's lamport")?;
                        e
                    }
                },
            };
            drop(lam);
            if expected > COUNTER_MAX {
                // a child of an event at lamport 2^53 − 1 would pass the cap
                return Err(Refusal::CounterOverflow);
            }
            if expected != r.lamport && !mutant!(SkipLamport) {
                return Err(Refusal::BadLamport {
                    event: ev(r.first())?,
                });
            }
            if r.start > 0 {
                let pred = RawId::new(r.agent, r.start - 1);
                // the cheap exact case (`Head`): the run's past holds every event taken so far, or
                // the graph and the predecessor is in the graph
                // the predecessor is the previous run's last event (its only parent): in its past
                let shortcut = on_prev.is_some_and(|(a, _, e, _)| a == r.agent && e == r.start)
                    || phase!(
                        GlKnown,
                        if run_past.at_head {
                            head.known(self, pred)
                        } else {
                            run_past.covers_graph && self.has(pred)
                        }
                    );
                let in_past = if shortcut {
                    hits.line_shortcut += 1;
                    count!(CountLineHead, 1);
                    // it answers as the walk would (test builds:
                    // every time it fires)
                    #[cfg(feature = "unstable-verify-shortcuts")]
                    {
                        let skip = check_skipped!(lenient HeadIgnoresFrontier);
                        if !skip {
                            bench_count!(CheckLineShortcut, r.parents.len());
                            if view.reaches(pred, &r.parents) != Some(true) {
                                shortcut_disagreed!("V04");
                            }
                        }
                    }
                    Some(true)
                } else {
                    hits.line_walk += 1;
                    count!(CountLineWalk, 1);
                    // a compacted predecessor answers "in the past" at once: that stands only when
                    // the run's past holds S
                    if self.compacted(pred) && !false {
                        unread_ok(&view, &r.parents, "step 7's agent line")?;
                    }
                    let answer = view.reaches(pred, &r.parents);
                    if let Some(c) = counted {
                        c.add_walk_pops(view.take_pops());
                    }
                    answer
                };
                let in_past = if false {
                    in_past.map(|_| true)
                } else {
                    in_past
                };
                match in_past {
                    Some(true) => {}
                    Some(false) => {
                        return Err(Refusal::AgentLineFork {
                            event: ev(r.first())?,
                            spent: crate::refusal::WorkSpent::ZERO,
                        })
                    }
                    None => {
                        return Err(Refusal::Invariant {
                            name: "agent line outside the view",
                        })
                    }
                }
            }
            phase!(GlPending, view.pending.insert((r.agent, r.start), r));
            prev = Some((r.agent, r.start, r.end(), r.lamport));
            Ok(())
        });
        // V15: an own edit whose direct facts held passes step 7 by them; the full step refusing
        // it is a disagreement
        if own {
            // (test-only check removed)
            if lined.is_err() {
                own_edit_disagreed!();
            }
        }
        lined?;
        drop(line);
        let capped = matches!(admission, Admission::Client { .. }) || cap_planted(site, admission);
        if capped && !order.is_empty() && !self.stable.is_empty() {
            ran(site, 8);
            let above = self.resident_runs().saturating_add(order.len() as u64);
            if above > self.resident_cap {
                return Err(Refusal::ResidentCap {
                    spent: crate::refusal::WorkSpent::ZERO,
                });
            }
        }
        // 9. work units
        ran(site, 9);
        span!(GcWalk);
        let mut authors: Vec<u64> = order
            .iter()
            .filter_map(|&i| u.runs.get(i).map(|r| r.agent))
            .collect();
        authors.sort_unstable();
        authors.dedup();
        let m = self.charge_m();
        let n = u.wire_bytes;
        let reused = reuse.filter(|s| s.reusable(self, n, credit));
        let mut from_cut = reused.is_some_and(|s| s.from_cut);
        let mut d_hat = reused.map_or(0, |s| s.d_hat);
        let mut d_hat_b3 = reused.map_or(0, |s| s.d_hat_b3);
        let mut walk_logical = reused.map_or(0, |s| s.walk_logical);
        let mut d_hat_prime = reused.map_or(0, |s| s.d_hat_prime);
        // the floored walk's floor probe steps:
        // beside its pops, never in them (`over_f` and the bound faults read the pops alone)
        let mut floor_probe_steps = 0u64;
        let (d, walk, debits, path) = if let (Some(s), false) = (reused, cross_check) {
            (s.d, s.walk, s.debits.clone(), s.path)
        } else if order.is_empty() {
            (0, 0, Vec::new(), WalkPath::NoWalk)
        } else {
            let base = self.base_of(order.iter().filter_map(|&i| u.runs.get(i)));
            let floored = !self.stable.is_empty() && !mutant!(WalkIgnoresStable);
            let a = self.above_s.len() as u64;
            let logical =
                |dp: u64, dh: u64| super::stable::logical_cost(dp, dh, a, base.len() as u64);
            let unfloored: std::cell::OnceCell<UnflooredTerms> = std::cell::OnceCell::new();
            let unf = || {
                *unfloored.get_or_init(|| {
                    let (dp, dh) = if self.stable.is_empty() {
                        self.d_hat_pair(&base)
                    } else {
                        self.d_hat_pair_unfloored_local(&base)
                    };
                    let eff = super::stable::b3_d(dp, dh, a, None);
                    (
                        dp,
                        dh,
                        eff,
                        work::walk_bound(n, eff, m).saturating_add(credit),
                    )
                })
            };
            // the verdict's, L's and the ceilings' terms, read as a verdict site (test builds: a read of
            // a replica-local unfloored term in it while S is set panics, `stable::verdict_site`)
            let (b3_f, terms) = super::stable::verdict_site(|| {
                // d̂′ and d̂‴ from one pass over the base agents' lines (`Graph::d_hat_pair`)
                let (dp_f, dh_f) = self.d_hat_pair(&base);
                let eff_f = super::stable::b3_d(dp_f, dh_f, a, Some(self.weight_above));
                let b3_f = work::walk_bound(n, eff_f, m).saturating_add(credit);
                let terms = if floored {
                    (dp_f, dh_f, eff_f, b3_f)
                } else {
                    unf()
                };
                (b3_f, terms)
            });
            (d_hat_prime, d_hat, d_hat_b3) = (terms.0, terms.1, terms.2);
            walk_logical = logical(terms.0, terms.1);
            if work::walk_units(walk_logical, m) > terms.3 {
                // (test-only check removed)
                if let Some(c) = counted {
                    c.spend_at(d_hat, 0);
                }
                return Err(Refusal::Budget {
                    needed: work::walk_units(walk_logical, m),
                    spent: crate::refusal::WorkSpent::ZERO,
                });
            }
            let over_f = move |pops: u64, _: u64| work::walk_units(pops, m) > b3_f;
            let over_u = |pops: u64, _: u64| work::walk_units(pops, m) > unf().3;
            let dh_spend = d_hat;
            // outside test builds, nothing is recorded
            macro_rules! walk_bound_seen {
                ($site:expr, $pops:expr) => {
                    let _ = ($site, $pops);
                };
            }
            let over_budget = |site: u8, pops: u64| -> Refusal {
                if let Some(c) = counted {
                    c.walk_over_budget();
                    c.spend_at(dh_spend, pops);
                }
                walk_bound_seen!(site, pops);
                bound_fault(HoleAt::Step9(cx.site))
            };
            // a test-only bug: the floored walk and the floored d cut unmetered
            let skip_floored_meter = false;
            let metered = || -> Result<(Vec<(u64, u64)>, u64), Refusal> {
                match View::of(self)
                    .only_in(&self.frontier(), &base, &over_u)
                    .ok_or(Refusal::Invariant {
                        name: "base outside the graph",
                    })? {
                    Walk::Done { crossed, pops } => Ok((crossed, pops)),
                    Walk::OverBudget { pops } => Err(over_budget(3, pops)),
                    Walk::BaseLacksStable { .. } => Err(Refusal::Invariant {
                        name: "an unfloored walk met S",
                    }),
                    // W: the base's known closure lacks a compacted event, and there is no
                    // graph below it to count: as for a parent deeper than the prefix's kept
                    // lamports (step 6), a client is re-based and a relay or peer resynced from state.
                    // Exact when no path from the base to the event lies inside compacted history (a
                    // compacted event is the walk's leaf); otherwise conservative. A sound second
                    // guard, never relied on alone: alone (the floor off) it refuses honest peers whose base
                    // holds the event through compacted history. The relay or peer gets
                    // E264, `BelowStable`, naming the compacted event W met
                    Walk::CrossesCompacted { at, .. } => {
                        if let Some(c) = counted {
                            c.count(admission, true);
                        }
                        Err(match admission {
                            Admission::Client { .. } => Refusal::BaseTooOld {
                                runs_behind: 1,
                                spent: crate::refusal::WorkSpent::ZERO,
                            },
                            Admission::Relay | Admission::Peer => Refusal::BelowStable {
                                event: ev(RawId::new(at.0, at.1))?,
                                spent: crate::refusal::WorkSpent::ZERO,
                            },
                        })
                    }
                }
            };
            if mutant!(RefusesPastStable)
                && floored
                && self.is_compacted()
                && matches!(admission, Admission::Relay | Admission::Peer)
            {
                let e = self
                    .stable
                    .iter()
                    .next()
                    .copied()
                    .ok_or(Refusal::Invariant { name: "an empty S" })?;
                return Err(Refusal::BelowStable {
                    event: ev(e)?,
                    spent: crate::refusal::WorkSpent::ZERO,
                });
            }
            let cut_off = false;
            let replay = site == Site::Replay;
            let per_author = !replay || false;
            let cut = if cut_off {
                None
            } else {
                let decide = super::cut::Decide::Graph;
                self.cut_with(&base, floored, &over_u, decide, replay, per_author)
            };
            match cut {
                Some(super::cut::Cut::OverBudget { pops }) => return Err(over_budget(1, pops)),
                Some(super::cut::Cut::Done { pops, .. })
                    if floored && !skip_floored_meter && over_f(pops, 0) =>
                {
                    return Err(over_budget(2, pops))
                }
                Some(super::cut::Cut::Done { d, per_agent, pops }) => {
                    from_cut = true;
                    // it counts as the walk would (test and debug builds)
                    if shortcuts_checked!() {
                        let f = self.frontier();
                        let w = if floored {
                            View::of(self).only_in_above(&f, &base)
                        } else {
                            View::of(self).only_in(&f, &base, &|_, _| false)
                        };
                        let Some(Walk::Done { crossed, .. }) = w else {
                            panic!("the d cut fired where the walk doesn't finish: {w:?}")
                        };
                        let mut per: BTreeMap<u64, u64> = BTreeMap::new();
                        for (a, _) in &crossed {
                            *per.entry(*a).or_insert(0) += 1;
                        }
                        if replay {
                            per = per_agent.iter().copied().collect();
                        }
                        assert_eq!(
                            (crossed.len() as u64, per.into_iter().collect::<Vec<_>>()),
                            (d, per_agent.clone()),
                            "the d cut disagrees with the walk"
                        );
                    }
                    let debits: Vec<(u64, u64)> = per_agent
                        .iter()
                        .map(|(a, c)| (*a, c.saturating_mul(work::crossed_debit(m))))
                        .collect();
                    let path = if floored {
                        WalkPath::Floored
                    } else {
                        WalkPath::Metered
                    };
                    (d, pops, debits, path)
                }
                None => {
                    // the changes the floored walk's jump on f's flag alone skips: counted, not
                    // listed; d and the debits need the counts alone
                    let mut skipped = Skipped::default();
                    let (crossed, walk, path) = if floored {
                        let unmetered = |_: u64, _: u64| false;
                        let floored_over: &dyn Fn(u64, u64) -> bool = if skip_floored_meter {
                            &unmetered
                        } else {
                            &over_f
                        };
                        // an own edit's direct re-check: the walk from the frontier to a base
                        // equal to it finds nothing (see `Graph::check_own_edit`)
                        let w = if own_direct {
                            Walk::Done {
                                crossed: Vec::new(),
                                pops: 0,
                            }
                        } else {
                            View::of(self)
                                .only_in_above_counted_metered(
                                    &self.frontier(),
                                    &base,
                                    floored_over,
                                    &mut skipped,
                                )
                                .ok_or(Refusal::Invariant {
                                    name: "base outside the graph",
                                })?
                        };
                        floor_probe_steps = skipped.probe_steps;
                        // V15: the walk found nothing, as the direct re-check says
                        if own {
                            // (test-only check removed)
                            if !matches!(&w, Walk::Done { crossed, pops: 0 } if crossed.is_empty())
                            {
                                own_edit_disagreed!();
                            }
                        }
                        match w {
                            Walk::Done { crossed, pops } => (crossed, pops, WalkPath::Floored),
                            Walk::BaseLacksStable { crossed, pops, .. }
                                if mutant!(SkipStableCoverage) =>
                            {
                                (crossed, pops, WalkPath::Floored)
                            }
                            Walk::BaseLacksStable {
                                crossed,
                                uncovered,
                                pops,
                            } => match admission {
                                // the base doesn't contain S: the daemon re-bases it
                                Admission::Client { .. }
                                    if !plant_off!(self.plants, ClientFloorOff) =>
                                {
                                    if let Some(c) = counted {
                                        c.spend_at(dh_spend, pops);
                                    }
                                    if self.is_compacted() {
                                        if let Some(c) = counted {
                                            c.count(admission, false);
                                        }
                                    }
                                    return Err(Refusal::BaseTooOld {
                                        runs_behind: (crossed.len() as u64)
                                            .saturating_add(skipped.total)
                                            .saturating_add(uncovered),
                                        spent: crate::refusal::WorkSpent::ZERO,
                                    });
                                }
                                // not a legal update, whatever S's history: the relay or peer resyncs from
                                // state (one rule, the peer too). Test-only bugs set per document still turn
                                // it off, so W (`Walk::CrossesCompacted`) can be shown alone.
                                Admission::Relay | Admission::Peer
                                    if !mutant!(RelayWalksBelowStable)
                                        && !plant_off!(self.plants, SkipBelowCompacted)
                                        && !(admission == Admission::Peer
                                            && plant_off!(self.plants, PeerArmOff)) =>
                                {
                                    if let Some(c) = counted {
                                        c.count(admission, false);
                                        c.spend_at(dh_spend, pops);
                                    }
                                    let e = self.stable.iter().next().copied().ok_or(
                                        Refusal::Invariant {
                                            name: "a base lacking an empty S",
                                        },
                                    )?;
                                    return Err(Refusal::BelowStable {
                                        event: ev(e)?,
                                        spent: crate::refusal::WorkSpent::ZERO,
                                    });
                                }
                                // planted: the walk the rule replaced, with `ref_in_past`'s S shortcut after
                                // it (and a client only with its floor planted off, where W is its second guard)
                                Admission::Relay | Admission::Peer | Admission::Client { .. } => {
                                    let (dp_u, dh_u, eff_u, _) = unf();
                                    d_hat = dh_u;
                                    d_hat_prime = dp_u;
                                    d_hat_b3 = eff_u;
                                    walk_logical = logical(dp_u, dh_u);
                                    let (c, p) = metered()?;
                                    // the unfloored walk lists all it crosses
                                    skipped = Skipped::default();
                                    (c, p.saturating_add(pops), WalkPath::Metered)
                                }
                            },
                            Walk::OverBudget { pops } => return Err(over_budget(4, pops)),
                            // Unreachable by construction, kept as a typed refusal, never a
                            // panic. W fires only on an event the walk marks `At::Above` that is compacted
                            // (graph/causal.rs:502). A floored walk marks `At::Above` only an event outside S
                            // (`!in_stable(id)`, causal.rs:449-450; `in_stable` is `seq < l.stable`,
                            // graph/stable.rs:49-50). A compacted event is inside S: compaction takes only
                            // changes whose end is at or below the agent's S mark (`partition_point(|e| e.end()
                            // <= log.stable)`, graph/compact.rs:134), so `prefix.next <= stable` and `compacted`
                            // is `seq < prefix.next` (graph/store.rs:123-124); and S never moves back (a set
                            // that doesn't cover the old S is `StableRegress`, graph/stable.rs:95-96, :136-137).
                            // So no floored walk pops a compacted `At::Above` event.
                            Walk::CrossesCompacted { .. } => {
                                return Err(Refusal::Invariant {
                                    name: "a floored walk crossed compacted history",
                                })
                            }
                        }
                    } else {
                        // an own edit's direct re-check, as on the floored walk above
                        let (c, p) = if own_direct {
                            (Vec::new(), 0)
                        } else {
                            metered()?
                        };
                        // V15: the walk found nothing, as the direct re-check says
                        if own {
                            // (test-only check removed)
                            if !c.is_empty() || p != 0 {
                                own_edit_disagreed!();
                            }
                        }
                        (c, p, WalkPath::Metered)
                    };
                    let mut per: BTreeMap<u64, u64> = BTreeMap::new();
                    for (a, _) in &crossed {
                        let slot = per.entry(*a).or_insert(0);
                        *slot = slot.saturating_add(work::crossed_debit(m));
                    }
                    // the skipped changes, per author: the debit each popped one would add
                    for (a, k) in &skipped.per_agent {
                        let slot = per.entry(*a).or_insert(0);
                        *slot = slot.saturating_add(k.saturating_mul(work::crossed_debit(m)));
                    }
                    let d = (crossed.len() as u64).saturating_add(skipped.total);
                    (d, walk, per.into_iter().collect(), path)
                }
            }
        };
        if let Some(c) = counted {
            c.spend_at(d, walk);
        }
        if let Some(s) = reused {
            if (d, walk, &debits, d_hat) != (s.d, s.walk, &s.debits, s.d_hat) {
                // unstable-verify-shortcuts: the reused step-9 result disagreeing with the walk is
                // an engine bug, never an honest input: it panics. The plant lives in the
                // engine (`Step9ReusesStale`), which tells this site through `verify_site`
                #[cfg(feature = "unstable-verify-shortcuts")]
                {
                    let skip = check_skipped!(stale);
                    if !skip {
                        shortcut_disagreed!("V06");
                    }
                }
                return Err(STEP9_STALE);
            }
        }
        if !order.is_empty() {
            hits.d_cut = u64::from(from_cut);
            hits.d_walked = u64::from(!from_cut);
            hits.step9_reused = u64::from(reused.is_some());
        }
        let keys: Vec<(u64, u64)> = order.iter().map(|&i| key_of(i)).collect();
        let step9 = Step9 {
            at: self.applied,
            changes: self.changes,
            m,
            stable: self.stable.iter().copied().collect(),
            n,
            credit,
            path,
            d,
            walk,
            debits: debits.clone(),
            order: keys,
            from_cut,
            d_hat,
            d_hat_b3,
            walk_logical,
            d_hat_prime,
        };
        Ok(Plan {
            order,
            authors,
            d,
            walk,
            walk_steps: walk.saturating_add(floor_probe_steps),
            // the per-run S check's charge too, its questions' cost, never its pops P (L and B‴ don't read it)
            units: work::units(u.wire_bytes, d, m)
                .saturating_add(work::walk_units(per_run_pops, m)),
            maintenance: 0,
            charge: work::sender_charge(u.wire_bytes, m),
            charged_to: match admission {
                Admission::Client { agent } => Some(agent.get()),
                Admission::Relay | Admission::Peer => None,
            },
            debits,
            step9,
            hits,
        })
    }

    /// Apply a plan [`Graph::check`] made for `u` on this graph at its current apply
    /// position.
    /// Work units are counted and the sender charged either way;
    /// the crossed authors are debited only when the change enters.
    pub(crate) fn apply_plan(
        &mut self,
        u: &DecodedUpdate,
        plan: &Plan,
    ) -> Result<Option<crate::codec::id::ApplyPos>, Refusal> {
        self.apply_plan_noting(u, plan, None)
    }

    /// [`Graph::apply_plan`], noting the frontier changes in `undo` when it is armed (the
    /// store's append, `Store::arm_undo`).
    pub(crate) fn apply_plan_noting(
        &mut self,
        u: &DecodedUpdate,
        plan: &Plan,
        mut undo: Option<&mut super::undo::FrontierUndo>,
    ) -> Result<Option<crate::codec::id::ApplyPos>, Refusal> {
        // the only fallible step, done before anything is written
        let at = if plan.is_noop() {
            None
        } else {
            Some(
                self.applied
                    .checked_next()
                    .ok_or(Refusal::CounterOverflow)?,
            )
        };
        self.work_total = self.work_total.saturating_add(plan.units);
        self.maintenance_total = self.maintenance_total.saturating_add(plan.maintenance);
        self.hits.d_cut += plan.hits.d_cut;
        self.hits.d_walked += plan.hits.d_walked;
        self.hits.step9_reused += plan.hits.step9_reused;
        // the crossed authors are debited only for a change that enters: a
        // no-op (an all-held resend, an honest retry) is the sender's work, counted above and
        // charged below, and makes no innocent author look costly
        let debits: &[(u64, u64)] = if at.is_some() { &plan.debits } else { &[] };
        for (a, units) in debits {
            if let Some(log) = self.agents.get_mut(a) {
                log.debited = log.debited.saturating_add(*units);
            }
        }
        if let Some(at) = at {
            // the last events the update's own runs name: their runs are covered from `at` as they
            // are pushed (one write per run, not one more per child)
            let mut named: Vec<RawId> = plan
                .order
                .iter()
                .filter_map(|&i| u.runs.get(i))
                .flat_map(|r| r.parents.iter().copied())
                .collect();
            named.sort_unstable();
            named.dedup();
            for &i in &plan.order {
                if let Some(r) = u.runs.get(i) {
                    let last = RawId::new(r.agent, r.end().saturating_sub(1));
                    let is_named = named.binary_search(&last).is_ok();
                    self.push_run(r, at, is_named, undo.as_deref_mut());
                }
            }
            self.index_change(at.get());
            self.applied = at;
            self.changes_applied = self.changes_applied.saturating_add(1);
        }
        let charged_to = plan.charged_to;
        if let Some(a) = charged_to {
            // an agent has a meter once it holds events (a no-op from a fresh agent: none)
            if let Some(log) = self.agents.get_mut(&a) {
                log.charged = log.charged.saturating_add(plan.charge);
            }
        }
        Ok(at)
    }

    /// Check and apply in one step.
    pub(crate) fn admit(
        &mut self,
        u: &DecodedUpdate,
        admission: Admission,
    ) -> Result<Option<crate::codec::id::ApplyPos>, Refusal> {
        let checked = self.check(u, admission);
        let plan = checked?;
        self.apply_plan(u, &plan)
    }

    /// A local change by `agent` of `len` events on top of the frontier: the run to relay,
    /// already applied here, and its position. It goes through the same check as a remote
    /// update (one code path for every event).
    pub(crate) fn local_change(
        &mut self,
        agent: u64,
        len: u64,
        payload: Vec<u8>,
        inserts: bool,
    ) -> Result<(super::DecodedRun, crate::codec::id::ApplyPos), Refusal> {
        if !valid_agent(agent) {
            return Err(Refusal::BadAgent);
        }
        let parents = self.frontier();
        let mut lamport = 0u64;
        for p in &parents {
            let l = self.lamport_of(*p).ok_or(Refusal::Invariant {
                name: "frontier outside the graph",
            })?;
            lamport = lamport.max(l.saturating_add(1));
        }
        let run = super::DecodedRun {
            agent,
            start: self.judged_next_seq(agent),
            len,
            lamport,
            parents,
            payload: Some(payload),
            inserts,
            provenance: false,
            purged: false,
            merge: false,
        };
        let u = DecodedUpdate {
            runs: vec![run],
            wire_bytes: 0,
        };
        let agent_id = agent_id(agent)?;
        let at = self
            .admit(&u, Admission::Client { agent: agent_id })?
            .ok_or(Refusal::Invariant {
                name: "a local change applied nothing",
            })?;
        let run = u.runs.into_iter().next().ok_or(Refusal::Invariant {
            name: "local run lost",
        })?;
        Ok((run, at))
    }
}

/// What one run of the checks is given besides the update: who sent it, the walk's credit, whether step 7
/// was run already, a step-9 result to reuse, the digests a resend owes, and where the check runs.
#[derive(Clone, Copy)]
struct CheckCtx<'a> {
    admission: Admission,
    credit: u64,
    skip_line: bool,
    reuse: Option<&'a Step9>,
    settled: &'a SettledDigests,
    site: Site,
    /// The document's counters of refusals on compacted history: the door's check only
    /// ([`Graph::check_settled`]); a store's own checks and the tests' bare graph checks never count.
    counted: Option<&'a CompactedRefusals>,
    limits: Option<&'a dyn Fn() -> Result<(), Refusal>>,
    /// The store's append of this engine's own edit ([`Graph::check_own_edit`]): steps 6, 7 and 9
    /// take direct re-checks when [`Graph::own_edit_facts`] hold (verify site V15).
    own: bool,
}

/// Where a graph check runs: what step 8 (the resident cap) needs to know besides the admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    /// `Engine::check_update` and `apply`: an update at the door.
    Door,
    /// The store's write check of a change this host is appending (its own edit, or one it took).
    Append,
    /// A load replaying the log records after the checkpoint.
    Replay,
}

// outside test builds, the cap is never put back
#[allow(unused_variables)]
fn cap_planted(site: Site, admission: Admission) -> bool {
    false
}

/// Whether sorted `parents` name two events on one agent's line (`MPCE-E1000`'s shape).
pub(crate) fn two_on_one_line(parents: &[RawId]) -> bool {
    parents
        .windows(2)
        .any(|w| matches!(w, [a, b] if a.agent == b.agent))
}

/// Debug and test builds: a run this replica writes itself (a
/// local edit, its fold's merges, a purge) names at most one parent on each agent's line
/// (`MPCE-E1000`). A writer breaking it is a bug: it panics here, before the store's write check
/// would refuse the run. A test-only bug turns its row red.
#[cfg(debug_assertions)]
pub(crate) fn assert_written_one_per_line(r: &crate::codec::EventRun) {
    let (a, s) = (r.agent.get(), r.seq.get());
    let mut last = None;
    for p in &r.parents {
        if last == Some(p.agent) {
            panic!("a local write {a}:{s} names two parents on one agent's line (MPCE-E1000)");
        }
        last = Some(p.agent);
    }
}

/// Whether step 1 refuses a change naming two parents on one agent's line (`MPCE-E1000`) at
/// `site`: at every site, the door, a store's write check (Append) and a load's replay, in the
/// same place of the order. Off only in test builds: under a test-only bug, at Append for the
/// append cost row's comparison, and while a test plays a build from before the rule
/// (`PRE_E1000`).
pub(crate) fn own_line_rule(site: Site) -> bool {
    if false {
        return false;
    }
    if false && site == Site::Append {
        return false;
    }
    true
}

#[allow(unused_variables)]
#[inline]
fn ran(site: Site, step: u8) {}

impl Graph {
    /// The resend below S: the seq below which every event of `agent` an update carries is
    /// held on this replica, whatever the update says of it. S's mark on the agent's line, the same
    /// on every representation (the compacted prefix and a run's boundaries play no part).
    ///
    /// Defence (i), for a mark inside a held change (`set_stable` refuses such an S, `MPCE-E573`,
    /// so only a plant reaches it): the end of that change, so the part of a resend lying inside it
    /// is held without a compare. The loss is narrow and stated: an equivocating resend of the
    /// part of that one change above S isn't `Equivocation`.
    pub(crate) fn below_s_cut(&self, agent: u64) -> u64 {
        // a tiered agent: its floor's next, S's mark on its line (its line is wholly in S)
        let Some(l) = self.agents.get(&agent) else {
            return if false { 0 } else { self.floor_next(agent) };
        };
        let mark = l.stable;
        let i = l.entries.partition_point(|e| e.end() <= mark);
        match l.entries.get(i) {
            Some(e) if e.start < mark => e.end(),
            _ => mark,
        }
    }

    /// Of `heads` (as [`Graph::resend_below_s_differs`] takes them), the held changes whose content
    /// digest is owed here and which the door can compare by reading their records: above the
    /// agent's compacted prefix, on the held change's own boundaries,
    /// not purged, with a payload. As `(agent, start)`, the keys `Store::owed_digests` takes.
    pub(crate) fn below_s_owed(&self, heads: &[DecodedRun]) -> Vec<OwedKey> {
        heads
            .iter()
            .filter(|r| !r.purged && r.payload.is_some())
            .filter(|r| {
                self.agents.get(&r.agent).is_some_and(|l| {
                    r.start >= l.prefix().next
                        && l.entry_at(r.start).is_some_and(|e| {
                            e.start == r.start && e.len == r.len && e.content == ContentDigest::Owed
                        })
                })
            })
            .map(|r| (r.agent, r.start))
            .collect()
    }

    /// Of `heads` (the parts of an update's runs below their agents' cuts, `crate::below_s`, each
    /// with its payload), how many this replica can TELL differ from what it holds: a head that is
    /// not a held change (other boundaries, or across the compacted prefix's end), a held change's
    /// head with another lamport or parents, or another content digest where the change's digest is
    /// known here; and an agent's resend of its whole compacted prefix whose keyed chains differ.
    /// Returned as `(agent, start, len)`, one per differing run (a whole prefix: `(agent, 0, its
    /// end)`): `Meter::refused_resend_below_s` counts them, and the door raises a
    /// `PeerSignal::ResendDiffersBelowS` for each.
    pub(crate) fn resend_below_s_differs(
        &self,
        heads: &[DecodedRun],
        settled: &SettledDigests,
    ) -> Vec<(u64, u64, u64)> {
        let mut differs: Vec<(u64, u64, u64)> = Vec::new();
        // the heads inside each agent's compacted prefix, in seq order (`heads` is sorted by agent
        // and start), for the whole-prefix chains
        let mut below: BTreeMap<u64, Vec<&DecodedRun>> = BTreeMap::new();
        for r in heads {
            let Some(l) = self.agents.get(&r.agent) else {
                // a tiered agent: a head inside its floor can't be told (no chain is kept);
                // one across the floor's end is not a held change
                let next = self.compacted_next(r.agent);
                if next == 0 || r.end() > next {
                    differs.push((r.agent, r.start, r.len));
                }
                continue;
            };
            let base = l.prefix().next;
            if r.start < base {
                if r.end() > base {
                    differs.push((r.agent, r.start, r.len));
                } else {
                    below.entry(r.agent).or_default().push(r);
                }
                continue;
            }
            let Some(e) = l.entry_at(r.start).filter(|e| e.len == r.len) else {
                differs.push((r.agent, r.start, r.len));
                continue;
            };
            let held = match e.content {
                ContentDigest::Known(d) => Some(d),
                ContentDigest::Owed => settled.get(&(r.agent, r.start)).copied().flatten(),
                _ => None,
            };
            let content = match held {
                Some(d) if !r.purged && r.payload.is_some() => {
                    d != content_digest_keyed(&self.keyed, r)
                }
                _ => false,
            };
            if e.lamport != r.lamport || e.parents != r.parents || content {
                differs.push((r.agent, r.start, r.len));
            }
        }
        for (a, runs) in &below {
            let Some(p) = self.agents.get(a).map(|l| l.prefix()) else {
                continue;
            };
            let mut at = 0u64;
            let (mut st, mut ct) = ([0u8; 32], Some([0u8; 32]));
            let mut whole = true;
            for r in runs {
                if r.start != at {
                    whole = false;
                    break;
                }
                st = super::digest::prefix_link(
                    &self.keyed,
                    false,
                    *a,
                    &st,
                    &run_structure_keyed(&self.keyed, r),
                );
                ct = match ct {
                    Some(c) if !r.purged => Some(super::digest::prefix_link(
                        &self.keyed,
                        true,
                        *a,
                        &c,
                        &content_digest_keyed(&self.keyed, r),
                    )),
                    _ => None,
                };
                at = r.end();
            }
            if whole && at == p.next {
                let content = matches!((&p.content, &ct), (Some(x), Some(y)) if x != y);
                if st != p.structure || content {
                    differs.push((*a, 0, at));
                }
            }
        }
        differs
    }
}

/// A document's refusals at the door: every
/// `MPCE-E264` by kind (a relay, a peer: a base lacking S, on any replica, or on a compacted one a base
/// lacking compacted history it needs), `MPCE-E182` to a client on a compacted graph, and how many of
/// them W gave. Held by the document beside its meter, never by the graph (counters are not
/// state), and handed to the door's check ([`Graph::check_settled`]); a store's own
/// checks (a write's, a load's) and the tests' bare graph checks never count. Atomics because a
/// check takes `&self`.
#[derive(Debug, Default)]
pub(crate) struct CompactedRefusals {
    relay: std::sync::atomic::AtomicU64,
    peer: std::sync::atomic::AtomicU64,
    client: std::sync::atomic::AtomicU64,
    w: std::sync::atomic::AtomicU64,
    walk_over: std::sync::atomic::AtomicU64,
    /// [`Doc`'s refused work](crate::meter::Meter::refused_work_units), the sum of `Refusal::work_spent`.
    refused_work: std::sync::atomic::AtomicU64,
    /// The check in progress: step 9 was reached (0/1), and its `d` and raw pops so far.
    spend_reached: std::sync::atomic::AtomicU64,
    spend_d: std::sync::atomic::AtomicU64,
    spend_pops: std::sync::atomic::AtomicU64,
    /// The other walks' raw pops in the check in progress (the agent line's, the causal past's, the merge walk's).
    spend_extra: std::sync::atomic::AtomicU64,
    spend_charged: std::sync::atomic::AtomicU64,
    resend_below_s: std::sync::atomic::AtomicU64,
}

impl Clone for CompactedRefusals {
    fn clone(&self) -> Self {
        let r = |a: &std::sync::atomic::AtomicU64| {
            std::sync::atomic::AtomicU64::new(a.load(std::sync::atomic::Ordering::Relaxed))
        };
        CompactedRefusals {
            refused_work: r(&self.refused_work),
            spend_reached: r(&self.spend_reached),
            spend_d: r(&self.spend_d),
            spend_pops: r(&self.spend_pops),
            spend_extra: r(&self.spend_extra),
            spend_charged: r(&self.spend_charged),
            relay: r(&self.relay),
            peer: r(&self.peer),
            client: r(&self.client),
            w: r(&self.w),
            walk_over: r(&self.walk_over),
            resend_below_s: r(&self.resend_below_s),
        }
    }
}

impl CompactedRefusals {
    fn count(&self, admission: Admission, by_w: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        match admission {
            Admission::Relay => self.relay.fetch_add(1, Relaxed),
            Admission::Peer => self.peer.fetch_add(1, Relaxed),
            Admission::Client { .. } => self.client.fetch_add(1, Relaxed),
        };
        if by_w {
            self.w.fetch_add(1, Relaxed);
        }
    }

    /// One step-9 walk-budget refusal, or a record's raw walk past its ceiling (the append test's
    /// bound fault, `Graph::record_walk_bound_fault`).
    pub(crate) fn walk_over_budget(&self) {
        self.walk_over
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// A check starts: nothing spent yet.
    pub(crate) fn spend_reset(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        self.spend_reached.store(0, Relaxed);
        self.spend_d.store(0, Relaxed);
        self.spend_pops.store(0, Relaxed);
        self.spend_extra.store(0, Relaxed);
        self.spend_charged.store(0, Relaxed);
    }

    /// `pops` of frame-only work charged before it runs (the NotFollowed scan's P_frame).
    pub(crate) fn add_charged_pops(&self, pops: u64) {
        self.spend_charged
            .fetch_add(pops, std::sync::atomic::Ordering::Relaxed);
    }

    /// The frame-only work charged in the check in progress, in pops.
    pub(crate) fn read_charged_pops(&self) -> u64 {
        self.spend_charged
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `pops` more raw pops of a walk other than step 9's (work_spent's `local_walk_units`).
    pub(crate) fn add_walk_pops(&self, pops: u64) {
        self.spend_extra
            .fetch_add(pops, std::sync::atomic::Ordering::Relaxed);
    }

    /// Step 9 has reached `d` crossed changes and `pops` raw pops (work_spent's `units` and `local_walk_units`).
    pub(crate) fn spend_at(&self, d: u64, pops: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.spend_reached.store(1, Relaxed);
        self.spend_d.store(d, Relaxed);
        self.spend_pops.store(pops, Relaxed);
    }

    /// `(step 9 reached, d, raw pops of every walk so far)` of the check in progress.
    pub(crate) fn read_spend(&self) -> (bool, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.spend_reached.load(Relaxed) != 0,
            self.spend_d.load(Relaxed),
            self.spend_pops
                .load(Relaxed)
                .saturating_add(self.spend_extra.load(Relaxed)),
        )
    }

    /// A refusal's work, counted once by the call that refused.
    pub(crate) fn add_refused_work(&self, total: u64) {
        self.refused_work
            .fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    }

    /// `Meter::refused_work_units`.
    pub(crate) fn read_refused_work(&self) -> u64 {
        self.refused_work.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `n` below-S resends dropped as held that differ from what this replica holds
    /// (`Graph::resend_below_s_differs`).
    pub(crate) fn resend_below_s(&self, n: u64) {
        self.resend_below_s
            .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// The below-S resends counted (`Meter::refused_resend_below_s`).
    pub(crate) fn read_resend_below_s(&self) -> u64 {
        self.resend_below_s
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The step-9 walk-budget refusals counted (`Meter::walk_over_budget`).
    pub(crate) fn read_walk_over(&self) -> u64 {
        self.walk_over.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `(relay, peer, client, w)`.
    pub(crate) fn read(&self) -> (u64, u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.relay.load(Relaxed),
            self.peer.load(Relaxed),
            self.client.load(Relaxed),
            self.w.load(Relaxed),
        )
    }
}
