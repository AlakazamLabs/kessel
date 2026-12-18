//! The stability frontier S on the event graph: what every participant that counts is known
//! to hold.
//!
//! **Who computes S.** The host's sync layer, from send-seq reports, by the daemon's rules
//! (admission, grace, catch-up windows, the adaptive lag bound, the lag rule). Its S is a log
//! position: a prefix of this replica's apply order. The graph
//! takes S either as that position ([`Graph::set_stable_at`]) or as any version it holds
//! ([`Graph::set_stable`], `Engine::set_stable`'s graph half).
//!
//! **How the graph holds it.** S is causally closed, and an agent's events are causally
//! ordered (admission checks it, `MPCE-E195`), so S holds a prefix of every agent's line:
//! one mark per agent (`AgentLog::stable`, events `(a, s)` with `s < mark` are in S). Membership
//! is one lookup; S's maximal events are kept as `Graph::stable` (for `ReadText::stable`).
//!
//! **The rules.**
//! - S only advances: a version whose closure doesn't contain the current S is
//!   `MPCE-E187 stable_regress`, nothing changed. An event the replica doesn't hold is
//!   `MPCE-E260`.
//! - Advancing costs O(newly stable changes × parents + |old S frontier|): a walk from the new
//!   version that never descends into the old S. Over a document's life each change becomes
//!   stable once.
//! - **The d walk uses S as its floor** (`causal.rs`, `View::only_in_above`): it never
//!   descends below S, so its cost is O(changes above S), flat in the history below. Its result
//!   is unchanged when the update's base contains S; when it doesn't, the walk says so (a
//!   client update is then `MPCE-E182 base_too_old`: the daemon re-bases it; a relay
//!   falls back to the metered walk).
//! - **Resident cap** (`MPCE-E963`): a **client's** update that would put more than
//!   [`Graph::resident_cap`] changes above S is refused, nothing changed: the backstop behind
//!   the host's backpressure, at the door. It applies only once S is set, and never
//!   to a host's own change, a relay, a peer's update or a load's replay (peers are metered,
//!   not capped: a peer's catch-up can pass the cap on its own new
//!   runs and would be refused at every receiver, as relays were): a document past it keeps
//!   working, and `Meter::resident_above_cap` says by how much. Its value is
//!   `Config::resident_cap`, on the graph from creation and before a load's
//!   first record.

use std::collections::BTreeMap;

use super::{Graph, RawId};
use crate::refusal::Refusal;

pub(crate) const RESIDENT_CAP: u64 = 100_000;

/// The logical walk cost
/// L = 2·d̂′ + d̂‴ + A_aboveS + |b| (the proven bound on the walk's pops above S).
pub(crate) fn logical_cost(d_hat_prime: u64, d_hat: u64, a: u64, base: u64) -> u64 {
    d_hat_prime
        .saturating_mul(2)
        .saturating_add(d_hat)
        .saturating_add(a)
        .saturating_add(base)
}

/// B‴'s d from the logical cost's terms: ⌈min(2·d̂′ + d̂‴ + A_aboveS, 3·W + A_aboveS) / 2⌉ (`w`: the clamp, floored
/// only; d̂′ ≤ W and d̂‴ ≤ W, so it never binds honestly and caps a desync).
pub(crate) fn b3_d(d_hat_prime: u64, d_hat: u64, a: u64, w: Option<u64>) -> u64 {
    let x = d_hat_prime
        .saturating_mul(2)
        .saturating_add(d_hat)
        .saturating_add(a);
    let x = match w {
        Some(w) => {
            let clamp = w.saturating_mul(3).saturating_add(a);
            // the clamp never binds: d̂′ ≤ W and d̂‴ ≤ W by the counters'
            // definition, so 2·d̂′ + d̂‴ + A_aboveS ≤ 3·W + A_aboveS; past it the counters disagree
            // (a desync: a bug, read at its step). Debug builds only; test builds count each check
            // (`CLAMP_CHECKED`) for the frontier property test's row
            debug_assert!(
                x <= clamp,
                "b3_d: the clamp binds: 2·d̂′ + d̂‴ + A = {x} > 3·W + A = {clamp} (d̂′ {d_hat_prime}, d̂‴ {d_hat}, A {a}, W {w}): the counters desynced"
            );
            x.min(clamp)
        }
        None => x,
    };
    x.div_ceil(2)
}

pub(crate) fn verdict_site<T>(f: impl FnOnce() -> T) -> T {
    f()
}

/// (d̂′, d̂‴) of one base at one floor.
pub(crate) type DPair = (u64, u64);

impl Graph {
    /// Whether event `id` is in S.
    pub(crate) fn in_stable(&self, id: RawId) -> bool {
        id.seq < self.stable_mark(id.agent)
    }

    /// S's mark on `agent`'s line (seqs `0 .. mark` are in S): its log's, or a tiered agent's floor
    /// next (its line is wholly in S), else 0.
    pub(crate) fn stable_mark(&self, agent: u64) -> u64 {
        match self.agents.get(&agent) {
            Some(l) => l.stable,
            None => self.floor.get(&agent).map_or(0, |f| f.next),
        }
    }

    /// S's maximal events, sorted (empty: nothing is stable yet).
    pub(crate) fn stable_frontier(&self) -> Vec<RawId> {
        self.stable.iter().copied().collect()
    }

    /// Changes above S (wholly or partly): the resident window, in runs.
    pub(crate) fn resident_runs(&self) -> u64 {
        self.changes.saturating_sub(self.stable_changes)
    }

    /// A change's weight in W and d̂: max(1, its
    /// parents of another agent). Each such parent is one more place the walk may enter a pure-line
    /// stretch of that agent, so the change accounts for that many pops; a change with
    /// none weighs 1. Fixed when the change is written: it reads the change's own parents only.
    pub(crate) fn change_weight(agent: u64, parents: &[RawId]) -> u64 {
        (parents.iter().filter(|p| p.agent != agent).count() as u64).max(1)
    }

    /// d̂, the walk budget's d for an update whose base is `base` (the held parents of its new
    /// runs). The changes above S,
    /// each at its [`Graph::change_weight`] (W, `Graph::weight_above`), less, for each agent with an
    /// event in `base`, its **pure-line** changes above S that lie wholly at or below its highest event
    /// there (each weighs 1: its one parent is its agent's previous event). Those are the changes the
    /// walk can jump over; every other change it may pop, as often as its weight says. Read
    /// from the counters and the agent lines, never from the walk, so a bound built on it isn't
    /// circular.
    ///
    /// **d̂ ≥ d.** Every change the walk counts as crossed is above S (wholly or partly) and outside
    /// the base's past, so not one this subtracts, and each weighs at least 1. It is more than d by
    /// what the walk may pop beside the crossed changes: the base agents' changes that aren't
    /// pure-line, and every change's weight past 1. **d̂ ≤ W**, the weighted resident count, ≤
    /// `parents_per_event`·|F∖S|. With S unset every change counts as above S.
    ///
    /// Cost O(|base| · log): per agent of the base, two binary searches on its line and two on its
    /// `ext` (the starts of its changes that aren't pure-line). A compacted prefix is in S (no entry,
    /// and not in W), so the searches never need it.
    pub(crate) fn d_hat(&self, base: &[RawId]) -> u64 {
        self.d_hat_terms(base, true)
    }

    pub(crate) fn d_hat_pair(&self, base: &[RawId]) -> DPair {
        bench_count!(DHatPair, base.len());
        let held = self.pure_held(base, true);
        (
            self.d_hat_prime_from(held, true),
            self.d_hat_from(held, true),
        )
    }

    /// (d̂′, d̂‴) floored at nothing: replica-local, as [`Graph::d_hat_unfloored_local`]; one pass.
    pub(crate) fn d_hat_pair_unfloored_local(&self, base: &[RawId]) -> DPair {
        self.local_read("d_hat_pair_unfloored_local");
        let held = self.pure_held(base, false);
        (
            self.d_hat_prime_from(held, false),
            self.d_hat_from(held, false),
        )
    }

    /// d̂‴ floored at nothing: REPLICA-LOCAL. A compacted prefix's pure-line
    /// changes are no longer on its agent line, so a compacted replica takes less off than a plain one
    /// holding the same changes at the same S. Only an unfloored walk reads it: S
    /// unset (where it is [`Graph::d_hat`]) or a planted path. Test builds: a read inside a
    /// [`verdict_site`] while S is set panics, unless a mutant made the walk unfloored.
    pub(crate) fn d_hat_unfloored_local(&self, base: &[RawId]) -> u64 {
        self.local_read("d_hat_unfloored_local");
        self.d_hat_terms(base, false)
    }

    /// d̂′ floored at nothing: replica-local, as [`Graph::d_hat_unfloored_local`].
    pub(crate) fn d_hat_prime_unfloored_local(&self, base: &[RawId]) -> u64 {
        self.local_read("d_hat_prime_unfloored_local");
        self.d_hat_prime_terms(base, false)
    }

    /// Test builds: the verdict-site check of a replica-local read.
    fn local_read(&self, what: &str) {
        let _ = what;
    }

    /// The walk bound's d for `base`: ⌈min(2·d̂′ + d̂‴ + A_aboveS, 3·W + A_aboveS) / 2⌉, floored
    /// as [`Graph::d_hat`], so `walk_bound(n, it, m)` ≥ k·(2·n + 2·d̂′ + d̂‴ + A_aboveS)·log + c, which
    /// L = 2·d̂′ + d̂‴ + A_aboveS + |b| never passes with |b| ≤ 2·n. What the store's ceilings take, as
    /// step 9's verdict does (`Step9::d_hat_b3`).
    pub(crate) fn d_hat_b3(&self, base: &[RawId]) -> u64 {
        let a = self.above_s.len() as u64;
        verdict_site(|| {
            let (dp, dh) = self.d_hat_pair(base);
            b3_d(dp, dh, a, Some(self.weight_above))
        })
    }

    /// d̂′: the changes above S, each at weight 1, less the same base
    /// agents' pure-line changes wholly at or below their base events [`Graph::d_hat`] takes off,
    /// floored at S. Every non-pure or crossed change the walk pops is one
    /// of these. Read from the counters (`changes`, `stable_changes`) and the agent
    /// lines alone, like d̂‴, so every replica holding the same changes, at the same S, counts it
    /// alike whatever its representation (a compacted prefix is in S) or the order it took them in.
    pub(crate) fn d_hat_prime(&self, base: &[RawId]) -> u64 {
        self.d_hat_prime_terms(base, true)
    }

    fn d_hat_prime_terms(&self, base: &[RawId], floored: bool) -> u64 {
        self.d_hat_prime_from(self.pure_held(base, floored), floored)
    }

    /// d̂′ from `held` (the base agents' pure-line changes [`Graph::pure_held`] counts at that floor).
    fn d_hat_prime_from(&self, held: u64, floored: bool) -> u64 {
        let total = if floored {
            self.resident_runs()
        } else {
            self.changes
        };
        let d = total.saturating_sub(held);
        if false {
            0
        } else {
            d
        }
    }

    /// [`Graph::d_hat`] floored at S (`floored`), or at nothing: W plus every change wholly in S at
    /// weight 1 (`stable_changes`: a compacted change keeps no parents, so the changes in S all weigh
    /// 1 here, the same before and after a compaction and a load), less the same base agents'
    /// pure-line changes wholly at or below their base events. Equal to the floored one while S is
    /// unset. The unfloored one is for a walk that descends below S: with S set only a planted path
    /// (the floor or a relay's arm off, `WalkIgnoresStable`); read through
    /// [`Graph::d_hat_unfloored_local`].
    fn d_hat_terms(&self, base: &[RawId], floored: bool) -> u64 {
        self.d_hat_from(self.pure_held(base, floored), floored)
    }

    /// d̂‴ from `held` (as [`Graph::d_hat_prime_from`]).
    fn d_hat_from(&self, held: u64, floored: bool) -> u64 {
        let total = if floored {
            self.weight_above
        } else {
            self.weight_above.saturating_add(self.stable_changes)
        };
        let d = total.saturating_sub(held);
        // planted (a test-only Cargo feature, in a build WITHOUT cfg(test): the `walk_past_b_release` row):
        // d̂ reads zero, as a desync would make it, for the bound fault's release half
        if false {
            0
        } else {
            d
        }
    }

    /// The base agents' pure-line changes wholly at or below their base events, above the floor
    /// (`floored`) or not: what d̂‴ and d̂′ take off (each weighs 1). O(|base| · log).
    fn pure_held(&self, base: &[RawId], floored: bool) -> u64 {
        let mut top: BTreeMap<u64, u64> = BTreeMap::new();
        for b in base.iter().filter(|b| self.has(**b)) {
            let t = top.entry(b.agent).or_insert(0);
            *t = (*t).max(b.seq.saturating_add(1));
        }
        let mut held = 0u64;
        for (a, upto) in top {
            held = held.saturating_add(self.pure_held_on(a, upto, floored));
        }
        held
    }

    /// One agent's term of [`Graph::pure_held`]: its pure-line changes above the floor (`floored`)
    /// that end at or below `upto` (1 + the base's highest seq on it; 0: none).
    /// O(log).
    pub(crate) fn pure_held_on(&self, a: u64, upto: u64, floored: bool) -> u64 {
        let Some(l) = self.agents.get(&a) else {
            return 0;
        };
        // the changes above the floor (end past the mark) that end at or below the base's event
        let above = if floored {
            l.entries.partition_point(|e| e.end() <= l.stable)
        } else {
            0
        };
        let within = l.entries.partition_point(|e| e.end() <= upto);
        if within <= above {
            return 0;
        }
        // of those, the ones that aren't pure-line: `ext` holds their starts, sorted
        let (Some(lo), Some(hi)) = (
            l.entries.get(above).map(|e| e.start),
            l.entries.get(within - 1).map(|e| e.start),
        ) else {
            return 0;
        };
        let not_pure = l
            .ext
            .partition_point(|s| *s <= hi)
            .saturating_sub(l.ext.partition_point(|s| *s < lo));
        (within - above).saturating_sub(not_pure) as u64
    }

    /// (d̂′, d̂‴) floored at S from a base's `held` (its [`Graph::pure_held`]): [`Graph::d_hat_pair`]
    /// without the pass over the base (the per-run S check's incremental d̂).
    pub(crate) fn d_hat_pair_from_held(&self, held: u64) -> DPair {
        (
            self.d_hat_prime_from(held, true),
            self.d_hat_from(held, true),
        )
    }

    /// [`Graph::pure_held`] floored, for the per-run S check's incremental d̂ and its row.
    pub(crate) fn pure_held_floored(&self, base: &[RawId]) -> u64 {
        self.pure_held(base, true)
    }

    pub(crate) fn pure_held_floored_set(&self, base: &super::pset::PSet) -> u64 {
        let mut top: BTreeMap<u64, u64> = BTreeMap::new();
        for b in base.iter().filter(|b| self.has(*b)) {
            let t = top.entry(b.agent).or_insert(0);
            *t = (*t).max(b.seq.saturating_add(1));
        }
        top.into_iter().fold(0u64, |h, (a, upto)| {
            h.saturating_add(self.pure_held_on(a, upto, true))
        })
    }

    /// Advance S to the closure of `v` (any version this replica holds). `MPCE-E260` if an
    /// event of `v` isn't held; `MPCE-E187` if the closure of `v` doesn't contain the current
    /// S. Nothing changes on a refusal. Setting S to what it is is a no-op.
    pub(crate) fn set_stable(&mut self, v: &[RawId]) -> Result<(), Refusal> {
        self.set_stable_moved(v).map(drop)
    }

    /// [`Graph::set_stable`], returning what moved ([`Moved`]: O(the moved marks), where a
    /// diff of [`Graph::stable_marks`] around the step visits every agent).
    pub(crate) fn set_stable_moved(&mut self, v: &[RawId]) -> Result<Moved, Refusal> {
        let adv = self.checked_advance(v)?;
        // compaction chains the digests of what it drops: nothing owed may reach it, and nothing
        // has moved yet
        if !self.owed_in_advance(&adv).is_empty() {
            return Err(OWED_AT_COMPACTION);
        }
        let moved = self.apply_advance(adv);
        self.maybe_compact();
        Ok(moved)
    }

    /// `Engine::set_stable`'s first half: everything that can refuse, with nothing moved, the compaction
    /// switch as the step will set it included (`compaction`, never written here). The plan names
    /// the owed digests the caller settles first and C as it will be if the step compacts, so the
    /// caller collapses the text below C under a stage, then commits with
    /// [`Graph::commit_stable`], which can't refuse: a refused step changes nothing.
    pub(crate) fn plan_stable(&self, v: &[RawId], compaction: bool) -> Result<StablePlan, Refusal> {
        let adv = self.checked_advance(v)?;
        let fires = self.fires_after(&adv, compaction);
        let owed = if fires {
            self.owed_under(&adv)
        } else {
            Vec::new()
        };
        let compacts = fires.then(|| self.nexts_after(&adv));
        Ok(StablePlan {
            adv,
            compaction,
            owed,
            compacts,
        })
    }

    /// After the caller settled `plan.owed`: `OWED_AT_COMPACTION` if a digest the step drops is
    /// still owed (the settle planted off), with nothing moved. Reads only.
    pub(crate) fn plan_settled(&self, plan: &StablePlan) -> Result<(), Refusal> {
        if plan.compacts.is_some() && !self.owed_under(&plan.adv).is_empty() {
            return Err(OWED_AT_COMPACTION);
        }
        Ok(())
    }

    /// `Engine::set_stable`'s second half: the compaction switch, S and C move. Can't refuse.
    pub(crate) fn commit_stable(&mut self, plan: StablePlan) -> Moved {
        let r = self.commit_stable_polled(plan, None);
        debug_assert!(r.is_ok(), "an unpolled S step refused");
        r.unwrap_or_default()
    }

    /// [`Graph::commit_stable`] on the Swap's throw-away pre-encode copy (only: `cancel` `Some`;
    /// the live `set_stable` takes the unpolled form, which never refuses): its cancel polled
    /// every [`crate::history::CANCEL_POLL_STRIDE`] pieces and changes of the advance and the
    /// compaction, one count (`CancelWalk::CommitStable`, `MPCE-E1082`). A cancel leaves the
    /// graph part moved: the caller drops the copy, never keeps it.
    pub(crate) fn commit_stable_polled(
        &mut self,
        plan: StablePlan,
        cancel: Option<&crate::history::CutCancel>,
    ) -> Result<Moved, Refusal> {
        use crate::history::CancelWalk;
        let mut ticks = 0u64;
        self.compaction = plan.compaction;
        #[cfg(debug_assertions)]
        let before = self.compacted;
        let moved = swph_acc!(
            "cs.advance",
            self.apply_advance_polled(plan.adv, cancel, &mut ticks)
        )?;
        if self.compaction_fires(self.stable_changes) {
            swph_acc!(
                "cs.compact",
                self.compact_polled(cancel, &mut ticks, CancelWalk::CommitStable)
            )?;
        }
        #[cfg(debug_assertions)]
        {
            assert_eq!(
                plan.compacts.is_some(),
                self.compacted > before,
                "the plan and the compaction disagree on whether it ran"
            );
            if let Some(c) = &plan.compacts {
                assert_eq!(
                    *c,
                    self.prefix_nexts(),
                    "the plan and the compaction disagree on C"
                );
            }
        }
        Ok(moved)
    }

    /// The Swap's multi-writer target-S compaction, planned: S stays
    /// where it is and every change wholly in S compacts, whatever the amortized rule
    /// (`compaction_fires`) or the compaction switch says (a settle window's S moved with it off).
    /// The plan names the owed digests it drops and C as it will be, as an S step's does. `None`:
    /// nothing in S is left to compact. Reads only.
    pub(crate) fn plan_compact_to_s(&self) -> Option<StablePlan> {
        if self.stable_changes <= self.compacted {
            return None;
        }
        let adv = Advance {
            hi: BTreeMap::new(),
            covers_old: true,
        };
        Some(StablePlan {
            owed: self.owed_under(&adv),
            compacts: Some(self.nexts_after(&adv)),
            compaction: self.compaction,
            adv,
        })
    }

    /// [`Graph::plan_compact_to_s`]'s commit, after the caller settled `plan.owed` and collapsed
    /// the text below C: every change wholly in S compacts; S and the compaction switch stay as
    /// they are. Only the Swap's build calls it, on its throw-away pre-encode copy: `cancel` is
    /// polled every [`crate::history::CANCEL_POLL_STRIDE`] changes walked
    /// (`CancelWalk::CompactToS`, `MPCE-E1082`; the graph left part compacted, the copy dropped).
    pub(crate) fn commit_compact_to_s(
        &mut self,
        plan: StablePlan,
        cancel: Option<&crate::history::CutCancel>,
    ) -> Result<(), Refusal> {
        self.compact_polled(cancel, &mut 0, crate::history::CancelWalk::CompactToS)?;
        debug_assert_eq!(
            plan.compacts.as_ref(),
            Some(&self.prefix_nexts()),
            "the target-S plan and the compaction disagree on C"
        );
        Ok(())
    }

    /// Whether the step `adv` compacts under `compaction`: `maybe_compact`'s rule after the advance.
    fn fires_after(&self, adv: &Advance, compaction: bool) -> bool {
        // counted once (it was counted twice)
        let whole = self.whole_in(adv);
        let ready = self
            .stable_changes
            .saturating_add(whole)
            .saturating_sub(self.compacted);
        let stays = self
            .changes
            .saturating_sub(self.stable_changes.saturating_add(whole));
        compaction && ready > 0 && ready >= stays
    }

    /// The changes `apply_advance(adv)` makes whole.
    fn whole_in(&self, adv: &Advance) -> u64 {
        bench_count!(StableAgents, adv.hi.len());
        let whole = self.whole_moved(adv);
        #[cfg(debug_assertions)]
        {
            let every: u64 = self
                .agents
                .iter()
                .map(|(a, l)| {
                    let h = adv.hi.get(a).copied().unwrap_or(l.stable).max(l.stable);
                    (l.entries.partition_point(|e| e.end() <= h)
                        - l.entries.partition_point(|e| e.end() <= l.stable))
                        as u64
                })
                .sum();
            assert_eq!(
                whole, every,
                "STABLE-AGENTS: the moved agents' whole changes differ from every agent's"
            );
        }
        whole
    }

    /// The changes made whole by raising each mark of `adv.hi` (an agent it doesn't name, or names
    /// at or below its mark, makes none whole; an agent the graph doesn't hold has no change).
    fn whole_moved(&self, adv: &Advance) -> u64 {
        adv.hi
            .iter()
            .map(|(a, h)| {
                let Some(l) = self.agents.get(a) else {
                    return 0;
                };
                let h = (*h).max(l.stable);
                (l.entries.partition_point(|e| e.end() <= h)
                    - l.entries.partition_point(|e| e.end() <= l.stable)) as u64
            })
            .sum()
    }

    /// The owed digests of the changes wholly under `adv`'s marks (what a compaction there drops).
    fn owed_under(&self, adv: &Advance) -> AgentSeqs {
        let mut owed = Vec::new();
        for (a, l) in self.agents.iter() {
            let h = adv.hi.get(a).copied().unwrap_or(l.stable).max(l.stable);
            owed.extend(
                l.entries
                    .iter()
                    .take_while(|e| e.end() <= h)
                    .filter(|e| e.content == super::ContentDigest::Owed)
                    .map(|e| (*a, e.start)),
            );
        }
        owed
    }

    fn nexts_after(&self, adv: &Advance) -> AgentSeqs {
        let mut out: AgentSeqs = Vec::new();
        for (a, log) in self.agents.iter() {
            let mark = adv.hi.get(a).copied().unwrap_or(0).max(log.stable);
            let i = log.entries.partition_point(|e| e.end() <= mark);
            let next = i
                .checked_sub(1)
                .and_then(|l| log.entries.get(l))
                .map_or(log.prefix().next, |e| e.end());
            if next > 0 {
                out.push((*a, next));
            }
        }
        // the tiered agents: wholly in C, as `prefix_nexts` reads them
        out.extend(self.floor.iter().map(|(a, f)| (*a, f.next)));
        out.sort_unstable();
        out
    }

    fn checked_advance(&self, v: &[RawId]) -> Result<Advance, Refusal> {
        if !v.iter().all(|x| self.has(*x)) {
            return Err(Refusal::UnknownVersion);
        }
        let adv = self.stable_advance(v).ok_or(Refusal::Invariant {
            name: "S walk left the graph",
        })?;
        let regress_ok = false;
        if !adv.covers_old && !regress_ok {
            return Err(Refusal::StableRegress);
        }
        let part_ok = false;
        if !part_ok && self.part_of_a_change(&adv.hi).is_some() {
            return Err(Refusal::StablePartOfChange);
        }
        Ok(adv)
    }

    /// The first of `marks` (per agent, one past its last event in S) that cuts inside a held
    /// change: the event before it, which isn't its change's last. O(agents · log changes).
    pub(crate) fn part_of_a_change(&self, marks: &BTreeMap<u64, u64>) -> Option<RawId> {
        marks.iter().find_map(|(a, m)| {
            let l = self.agents.get(a)?;
            let i = l.entries.partition_point(|e| e.end() <= *m);
            let e = l.entries.get(i)?;
            (e.start < *m).then(|| RawId::new(*a, m - 1))
        })
    }

    /// What `adv` would drop that owes a digest: O(agents) unless it compacts, then O(what it drops).
    fn owed_in_advance(&self, adv: &Advance) -> Vec<(u64, u64)> {
        if !self.compaction {
            return Vec::new();
        }
        let mark = |a: u64, old: u64| adv.hi.get(&a).copied().unwrap_or(old).max(old);
        // the changes `apply_advance` makes whole (STABLE-AGENTS: the moved agents only, as `whole_in`)
        let whole = self.whole_in(adv);
        if !self.compaction_fires(self.stable_changes.saturating_add(whole)) {
            return Vec::new();
        }
        let mut owed = Vec::new();
        for (a, l) in self.agents.iter() {
            let h = mark(*a, l.stable);
            owed.extend(
                l.entries
                    .iter()
                    .take_while(|e| e.end() <= h)
                    .filter(|e| e.content == super::ContentDigest::Owed)
                    .map(|e| (*a, e.start)),
            );
        }
        owed
    }

    /// Advance S to the prefix of this replica's apply order through position `at` (an
    /// `ApplyPos` value, the tracker's unit): every change applied at a position `≤ at` (the tracker's S: received frontiers are prefixes of apply
    /// order). `MPCE-E260` past `applied_through`; `MPCE-E187` if that prefix doesn't contain
    /// the current S.
    pub(crate) fn set_stable_at(&mut self, at: u64) -> Result<(), Refusal> {
        if at > self.applied.get() {
            return Err(Refusal::UnknownVersion);
        }
        if self
            .agents
            .iter()
            .any(|(_, l)| l.prefix().next > 0 && l.prefix().max_at.get() > at)
        {
            return Err(Refusal::StableRegress);
        }
        let v = self.prefix_version(at).ok_or(Refusal::Invariant {
            name: "apply order outside the graph",
        })?;
        self.set_stable(&v)
    }

    /// The frontier of the changes applied at positions `≤ at`, through the forward-only cursor
    /// (O(changes since the last call); a call for an earlier position rebuilds from the start).
    pub(crate) fn prefix_version(&mut self, at: u64) -> Option<Vec<RawId>> {
        let n = self.order.partition_point(|(a, s)| {
            self.agents
                .get(a)
                .and_then(|l| l.entry_at(*s))
                .is_some_and(|e| e.at.get() <= at)
        });
        if n < self.prefix.0 {
            self.prefix = (0, self.prefix_tops());
        }
        while self.prefix.0 < n {
            let (a, s) = *self.order.get(self.prefix.0)?;
            let e = self.agents.get(&a)?.entry_at(s)?;
            for p in &e.parents {
                self.prefix.1.remove(p);
            }
            // the agent's previous event needs no removal: it is in the change's past, so it is
            // a parent (removed above) or below one (then never maximal)
            self.prefix.1.insert(RawId::new(a, e.end() - 1));
            self.prefix.0 += 1;
        }
        Some(self.prefix.1.iter().copied().collect())
    }

    /// The walk behind [`Graph::set_stable`]: the part of closure(`v`) above the current S, per
    /// agent as a new mark, and whether closure(`v`) contains the current S. Reads only.
    fn stable_advance(&self, v: &[RawId]) -> Option<Advance> {
        // new marks: per agent, one past the highest event of closure(v) reached above S (by
        // the agent line, every lower event of the agent is in closure(v) too)
        let mut hi: BTreeMap<u64, u64> = BTreeMap::new();
        // old-S events reached (as members of v or as parents): S is down-closed, so the old
        // S frontier is covered iff each of its events is reached, or lies below a reached
        // event of its agent
        let mut touched: BTreeMap<u64, u64> = BTreeMap::new();
        let mut stack: Vec<RawId> = v.to_vec();
        while let Some(x) = stack.pop() {
            // a tiered agent's event: in S, below its floor's mark
            let Some(log) = self.agents.get(&x.agent) else {
                if x.seq < self.stable_mark(x.agent) {
                    let t = touched.entry(x.agent).or_insert(0);
                    *t = (*t).max(x.seq + 1);
                    continue;
                }
                return None;
            };
            if x.seq < log.stable {
                let t = touched.entry(x.agent).or_insert(0);
                *t = (*t).max(x.seq + 1);
                continue;
            }
            let from = (*hi.get(&x.agent).unwrap_or(&0)).max(log.stable);
            if x.seq < from {
                continue; // already covered
            }
            hi.insert(x.agent, x.seq + 1);
            // every change starting in [from, x.seq]: its parents (a change starting below
            // `from` had its parents pushed already, or lies in S with them)
            let i = log.entries.partition_point(|e| e.start < from);
            for e in log.entries.iter_from(i).take_while(|e| e.start <= x.seq) {
                stack.extend_from_slice(&e.parents);
            }
            // the change holding `from` may start below it: its part in [from, x.seq] has the
            // event before `from` as its only parent, which is in S (covered by `hi` below, by
            // the agent line) or reached already
        }
        let covers_old = self.stable.iter().all(|s| {
            touched.get(&s.agent).is_some_and(|t| *t > s.seq)
                || hi.get(&s.agent).is_some_and(|h| *h > s.seq)
        });
        Some(Advance { hi, covers_old })
    }

    /// Raise the marks and recompute S's frontier and counters from an [`Advance`].
    fn apply_advance(&mut self, adv: Advance) -> Moved {
        let r = self.apply_advance_polled(adv, None, &mut 0);
        debug_assert!(r.is_ok(), "an unpolled advance refused");
        r.unwrap_or_default()
    }

    /// [`Graph::apply_advance`], `cancel` polled every [`crate::history::CANCEL_POLL_STRIDE`]
    /// pieces (`CancelWalk::CommitStable`, one count `ticks` with the step's compaction): the
    /// Swap's throw-away pre-encode copy only ([`Graph::commit_stable_polled`]).
    fn apply_advance_polled(
        &mut self,
        adv: Advance,
        cancel: Option<&crate::history::CutCancel>,
        ticks: &mut u64,
    ) -> Result<Moved, Refusal> {
        use crate::history::{stride_tick, CancelWalk};
        // the newly stable pieces of changes, in a causal order (lamport, then id)
        let mut pieces: Vec<(u64, u64, u64, u64, bool)> = Vec::new(); // (lamport, agent, from, to, whole start)
        let mut whole = 0u64;
        // W's part of the changes made whole (one add per change this loop visits anyway)
        let mut weight = 0u64;
        for (&a, &h) in &adv.hi {
            let Some(log) = self.agents.get(&a) else {
                continue;
            };
            let old = log.stable;
            if h <= old {
                continue;
            }
            let i = log.entries.partition_point(|e| e.end() <= old);
            for e in log.entries.iter_from(i).take_while(|e| e.start < h) {
                let from = e.start.max(old);
                let to = e.end().min(h);
                stride_tick(cancel, ticks, CancelWalk::CommitStable)?;
                pieces.push((e.lamport_at(from), a, from, to, from == e.start));
                if to == e.end() {
                    whole += 1;
                    weight = weight.saturating_add(Graph::change_weight(a, &e.parents));
                }
            }
        }
        swph_acc!("cs.sort", pieces.sort_unstable());
        for &(_, a, from, to, at_start) in &pieces {
            stride_tick(cancel, ticks, CancelWalk::CommitStable)?;
            if at_start {
                if let Some(e) = self.agents.get(&a).and_then(|l| l.entry_at(from)) {
                    for p in &e.parents {
                        self.stable.remove(p);
                    }
                }
            }
            if from > 0 {
                self.stable.remove(&RawId::new(a, from - 1));
            }
            self.stable.insert(RawId::new(a, to - 1));
        }
        let leaves_late = false;
        if leaves_late {
            let late: Vec<(u64, u64)> = self
                .above_s
                .keys()
                .filter(|(_, a)| self.agents.get(a).is_some_and(|l| l.next_seq() <= l.stable))
                .collect();
            for (t, a) in late {
                self.above_s.leave(a, t);
            }
        }
        let mut moved = Moved::new();
        for (a, h) in adv.hi {
            if let Some(log) = self.agents.get_mut(&a) {
                // (test-only check removed)
                if h > log.stable {
                    moved.push((a, log.stable, h));
                }
                let was_above = log.next_seq() > log.stable;
                log.stable = log.stable.max(h);
                // S passed the line's last event: the agent leaves the index (one op per agent whose
                // mark moved, at most)
                if was_above && log.next_seq() <= log.stable && !leaves_late {
                    if let Some(t) = top_lamport(log) {
                        self.above_s.leave(a, t);
                    }
                }
            }
        }
        self.stable_changes = self.stable_changes.saturating_add(whole);
        self.weight_above = self.weight_above.saturating_sub(weight);
        Ok(moved)
    }
}

/// `Graph::set_stable` would compact a change whose digest is owed; nothing changed. The host's next
/// step: `Engine::settle_digests`, then `set_stable` again. `Engine::set_stable` settles first, so it
/// doesn't meet this.
pub(crate) const OWED_AT_COMPACTION: Refusal = Refusal::Invariant {
    name: "a compaction met an owed digest: settle_digests, then set_stable again",
};

/// The top lamport of an agent's line: its last held event's (`None`: no entry).
pub(crate) fn top_lamport(l: &super::store::AgentLog) -> Option<u64> {
    l.entries
        .last()
        .map(|e| e.lamport_at(e.end().saturating_sub(1)))
}

/// **The agents above S**: every agent with an event in F∖S, keyed by
/// `(top lamport, agent)`: A_aboveS (its length) in the walk bounds. Kept as events
/// enter and leave F∖S: a change enters only through `Graph::push_entry` (apply, restore and a
/// compacted restore alike), one touch (its agent's old key out, the new one in); an agent leaves
/// as S's advance passes its last event (`apply_advance`), one op per agent whose mark moved.
/// A compaction drops only changes wholly in S, so it never changes the index; S's marks never
/// fall. O(log) per op on a copy-on-write map (a snapshot's clone is O(1)).
///
/// **Not state:** a function of the lines and the marks. Its `Debug` (the path digest sets it
/// aside)
/// prints its keys in order only, never the tree's shape, which
/// depends on the order of inserts and removes; it is excluded from the observable state
/// (`engine_observable`), on the condition of the recount rows (`above_s == {a : next_seq > mark}`
/// with their tops, after apply, S advance, compaction and both reloads).
#[derive(Clone, Default)]
pub(crate) struct AboveS(crate::cmap::ChunkMap<(u64, u64), ()>);

impl std::fmt::Debug for AboveS {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(self.0.iter().map(|(k, _)| k))
            .finish()
    }
}

impl AboveS {
    fn op() {}

    /// `agent`'s line has a new last change, its top lamport `top` (`old`: its key before, if it
    /// had one): one op.
    pub(crate) fn touch(&mut self, agent: u64, old: Option<u64>, top: u64) {
        if let Some(o) = old {
            self.0.remove(&(o, agent));
        }
        self.0.insert((top, agent), ());
        Self::op();
    }

    /// S passed `agent`'s last event (top lamport `top`): one op.
    pub(crate) fn leave(&mut self, agent: u64, top: u64) {
        self.0.remove(&(top, agent));
        Self::op();
    }

    /// The keys `(top, agent)` with `top ≥ from`, in order.
    pub(crate) fn at_or_above(&self, from: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.0.range_from(&(from, 0)).map(|(k, _)| *k)
    }

    /// Every key, in order.
    pub(crate) fn keys(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.at_or_above(0)
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// The map's node bytes (`Graph::heap_bytes`), O(1).
    pub(crate) fn heap_bytes(&self) -> usize {
        self.0.heap_bytes()
    }
}

/// Per agent, a seq (an owed change's start, or C's next): sorted by agent.
pub(crate) type AgentSeqs = Vec<(u64, u64)>;

pub(crate) type Moved = Vec<(u64, u64, u64)>;

/// An S step read and not yet done: see [`Graph::plan_stable`].
pub(crate) struct StablePlan {
    adv: Advance,
    compaction: bool,
    /// The owed digests of what the step compacts, for the caller to settle first.
    pub(crate) owed: AgentSeqs,
    /// What C will be, if this step compacts (`Graph::prefix_nexts` after it).
    pub(crate) compacts: Option<AgentSeqs>,
}

/// What a walk to a new S found.
struct Advance {
    /// Per agent, its new mark (one past the highest event of the new S).
    hi: BTreeMap<u64, u64>,
    /// Whether the new S contains the current one.
    covers_old: bool,
}
