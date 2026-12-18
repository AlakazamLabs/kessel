//! The fold: the one mechanism by which a local change, a
//! purge and a daemon's re-base name a frontier wider than `Limits::parents_per_event` (P). The
//! heads are folded by merge-only events of the author, in **one chain** (the agent line, E195:
//! each of an agent's events has the one before it in its past, so its merges can't form a
//! tree): the first merge takes P heads, each later one the merge before it and P − 1 more, and
//! the content run takes the last merge and the rest (≤ P − 1). So `m = ⌈(H − P) / (P − 1)⌉`
//! merges for H > P heads (17 → 1, 64 → 4, 256 → 16, 1,024 → 68 at P = 16), none otherwise.
//! Every merge's parents are heads of the frontier (pairwise concurrent) or the merge before it
//! (concurrent with every head it hasn't folded), so each passes `MPCE-E995`.

use super::{Graph, RawId};
use crate::refusal::Refusal;

/// A fold planned on one graph state: the merges (seq, lamport, parents) and the content run's
/// first seq, lamport and parents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FoldPlan {
    /// Each merge: its seq, lamport and parents (strictly ascending, ≥ 2).
    pub(crate) merges: Vec<(u64, u64, Vec<RawId>)>,
    /// The content run's first seq.
    pub(crate) start: u64,
    /// The content run's first lamport.
    pub(crate) lamport: u64,
    /// The content run's parents (strictly ascending, ≤ P).
    pub(crate) parents: Vec<RawId>,
    /// The frontier it was planned on (a debug aid: a fold used later is an honest concurrent
    /// change, never an error).
    pub(crate) planned_at: Vec<RawId>,
}

/// Planted bugs in the plan (tests only; each must fail its own row).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FoldPlants {
    /// A test-only fault: the first merge takes P + 1 heads.
    pub(crate) over_bound: bool,
    /// A test-only fault: one head is left out (the unsound cap).
    pub(crate) skips_head: bool,
    /// A test-only fault: the agent's previous event isn't put under the first merge.
    pub(crate) skips_own_line: bool,
    /// A test-only fault: the run also names the agent's two previous events,
    /// two parents on its own line (`MPCE-E1000`'s shape; the local self-check's row).
    pub(crate) own_line_twice: bool,
}

impl Graph {
    /// The fold of this graph's frontier for a change by `agent`, at most `ppe` parents per event.
    /// `ChangeTooLarge` (`MPCE-E980`, `parents_per_event`) only when `ppe` < 2 can't fold;
    /// `CounterOverflow` past the counters.
    pub(crate) fn plan_fold(
        &self,
        agent: u64,
        ppe: u32,
        plant: FoldPlants,
    ) -> Result<FoldPlan, Refusal> {
        let ppe = ppe as usize;
        let mut heads = self.frontier();
        let planned_at = heads.clone();
        let next = self.next_seq(agent);
        let lam = |ids: &[RawId], extra: Option<u64>| -> Result<u64, Refusal> {
            let mut l =
                extra.map_or(Ok(0), |e| e.checked_add(1).ok_or(Refusal::CounterOverflow))?;
            for p in ids {
                let x = self.lamport_of(*p).ok_or(Refusal::Invariant {
                    name: "frontier outside the graph",
                })?;
                l = l.max(x.checked_add(1).ok_or(Refusal::CounterOverflow)?);
            }
            Ok(l)
        };
        // planted (`own_line_twice`, tests only): the agent's two previous events added to the
        // run's parents, both below a head, so the lamport stays the heads'
        let twice = |mut ps: Vec<RawId>| -> Vec<RawId> {
            if plant.own_line_twice && next >= 2 {
                ps.extend([RawId::new(agent, next - 2), RawId::new(agent, next - 1)]);
                ps.sort_unstable();
                ps.dedup();
            }
            ps
        };
        if plant.skips_head && heads.len() > ppe {
            heads.pop();
        }
        if heads.len() <= ppe {
            let lamport = lam(&heads, None)?;
            let heads = twice(heads);
            return Ok(FoldPlan {
                merges: Vec::new(),
                start: next,
                lamport,
                parents: heads,
                planned_at,
            });
        }
        if ppe < 2 {
            return Err(Refusal::ChangeTooLarge {
                bound: "parents_per_event",
                over: None,
                remedy: crate::refusal::Remedy::NotApplicable,
            });
        }
        // planted (`skips_own_line`, tests only): the agent's previous event, a head, left out of
        // the fold entirely, so no merge holds the agent's line (E195). Skipping only the
        // predecessor's slot would leave it named beside the chain's own merge and trip E1000's
        // local self-check first
        if plant.skips_own_line && next > 0 {
            heads.retain(|h| *h != RawId::new(agent, next - 1));
        }
        // the agent line (E195): the first merge's past holds the agent's previous event
        if next > 0 && !plant.skips_own_line {
            let prev = RawId::new(agent, next - 1);
            let at = match heads.iter().position(|h| *h == prev) {
                Some(i) => i,
                None => {
                    let view = super::causal::View::of(self);
                    heads
                        .iter()
                        .position(|h| view.reaches(prev, &[*h]) == Some(true))
                        .ok_or(Refusal::Invariant {
                            name: "no head covers the agent's previous event",
                        })?
                }
            };
            let h = heads.remove(at);
            heads.insert(0, h);
        }
        let take = if plant.over_bound { ppe + 1 } else { ppe };
        let mut seq = next;
        let mut merges = Vec::new();
        // E195 from the update alone: a previous event no head equals is named by the first merge
        // itself, one of its
        // slots, so every merge names its predecessor and the door reads the line from the update.
        // The mutants keep the old fold (tests only)
        let old_fold = false;
        let names_prev = !old_fold
            && next > 0
            && !plant.skips_own_line
            && !planned_at.contains(&RawId::new(agent, next - 1));
        let slots = take - usize::from(names_prev);
        let mut first: Vec<RawId> = heads.drain(..slots.min(heads.len())).collect();
        if names_prev {
            first.push(RawId::new(agent, next - 1));
        }
        first.sort_unstable();
        let mut last_lam = lam(&first, None)?;
        merges.push((seq, last_lam, first));
        while heads.len() > ppe - 1 {
            let mut ps: Vec<RawId> = heads.drain(..ppe - 1).collect();
            let l = lam(&ps, Some(last_lam))?;
            ps.push(RawId::new(agent, seq));
            ps.sort_unstable();
            seq = seq.checked_add(1).ok_or(Refusal::CounterOverflow)?;
            merges.push((seq, l, ps));
            last_lam = l;
        }
        let l = lam(&heads, Some(last_lam))?;
        heads.push(RawId::new(agent, seq));
        heads.sort_unstable();
        let start = seq.checked_add(1).ok_or(Refusal::CounterOverflow)?;
        // the chain's lamports (the derived merge lamport): with M the greatest
        // lamport over the frontier the fold was planned on, the i-th merge (from 0) is M + 1 + i and
        // the content run M + 1 + k, k the merges: what the door derives at the content tail from the
        // chain's and the tail's readable parents (`Graph::check_fold_chain`). The frontier is never
        // compacted deep, so every lamport here is read (`lam`: an Invariant otherwise). The
        // test-only mutant keeps each merge's own lamport
        if false {
            return Ok(FoldPlan {
                merges,
                start,
                lamport: l,
                parents: heads,
                planned_at,
            });
        }
        let heads = twice(heads);
        let m1 = lam(&planned_at, None)?;
        let mut chained = Vec::with_capacity(merges.len());
        for (i, (s, _, p)) in merges.into_iter().enumerate() {
            chained.push((
                s,
                m1.checked_add(i as u64).ok_or(Refusal::CounterOverflow)?,
                p,
            ));
        }
        let tail = m1
            .checked_add(chained.len() as u64)
            .ok_or(Refusal::CounterOverflow)?;
        Ok(FoldPlan {
            merges: chained,
            start,
            lamport: tail,
            parents: heads,
            planned_at,
        })
    }
}
