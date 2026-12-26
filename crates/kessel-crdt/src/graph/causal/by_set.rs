//! Rule C's questions of a check share one walk per EXTERNAL SET.
//!
//! Rule C asks "is `t` in the past of this run" once per older sibling the author may not have
//! seen, and a run may ask many times. For a `t` this replica holds, the answer depends on the
//! run's external set alone (`super::super::set_key`: its held parents, closed through the runs of
//! the update below it): a path from the run to a held event leaves the update at one of them. So
//! the walk is kept by set, and all runs of one set share it. A `t` inside the update is in the
//! past only by a path inside the update (no held event names one that isn't held), so that walk
//! leaves every held event out; it is the run's own.
//!
//! A set's walk is [`Once`]'s, as a load's is: by falling lamport, going on where the last question
//! stopped, beside a walk for the question alone. So all the questions about one set take at
//! most 9/8 of one crossing of its past above S, and no question more than 9 times the steps of a
//! walk of its own ([`View::reaches_once`] has the argument). Building the sets is counted in the
//! same steps: one per parent edge read, one per element put into a set, one per element a walk
//! starts from.

use std::collections::{BTreeMap, BTreeSet};

use super::{Head, Once, RawId, View};
use crate::graph::pset::{PHasher, PSet, PSig};
use crate::graph::DecodedRun;

/// A distinct external set, and its walk once a question asked for it.
struct Kept<'a> {
    set: PSet,
    walk: Option<Once<'a>>,
}

/// The external sets of the update's runs, as far as rule C's questions needed them, and their walks.
/// Held by the [`View`] of one check, never by the document.
#[derive(Default)]
pub(super) struct SetWalks<'a> {
    /// Each run's set, by `(agent, start)`: an index in `kept`.
    set_of: BTreeMap<(u64, u64), usize>,
    kept: Vec<Kept<'a>>,
    by_sig: BTreeMap<PSig, Vec<usize>>,
}

impl<'a> SetWalks<'a> {
    /// The set of `run`, whose parents are `from`, and those of the update's runs below it.
    /// `None`: a parent is neither held nor in an earlier run of the update.
    fn set(&mut self, view: &View<'a>, run: (u64, u64), from: &[RawId]) -> Option<usize> {
        if let Some(k) = self.set_of.get(&run) {
            return Some(*k);
        }
        // the runs below without a set yet, by lamport: a parent's is below its child's
        let mut below: BTreeMap<(u64, (u64, u64)), &'a DecodedRun> = BTreeMap::new();
        let mut stack = from.to_vec();
        while let Some(p) = stack.pop() {
            view.add_pop();
            if view.graph.has(p) {
                continue;
            }
            let r = view.pending_run(p)?;
            let at = (r.agent, r.start);
            if !self.set_of.contains_key(&at) && below.insert((r.lamport, at), r).is_none() {
                stack.extend_from_slice(&r.parents);
            }
        }
        let h = PHasher::new(&view.graph.pset_key);
        for ((_, at), r) in below {
            let k = self.union(view, &h, &r.parents)?;
            self.set_of.insert(at, k);
        }
        let k = self.union(view, &h, from)?;
        self.set_of.insert(run, k);
        Some(k)
    }

    /// The set of a run whose parents are `from`, every run of the update among them having its own.
    fn union(&mut self, view: &View<'a>, h: &PHasher, from: &[RawId]) -> Option<usize> {
        let (mut own, mut inside) = (Vec::new(), BTreeSet::new());
        for p in from {
            if view.graph.has(*p) {
                own.push(*p);
            } else {
                let r = view.pending_run(*p)?;
                inside.insert(*self.set_of.get(&(r.agent, r.start))?);
            }
        }
        let set = |k: usize| self.kept.get(k).map(|x| &x.set);
        // the largest grows by the others
        let base = inside
            .iter()
            .copied()
            .max_by_key(|k| set(*k).map_or(0, PSet::len));
        let mut e = base.and_then(set).cloned().unwrap_or_default();
        let mut grown = base.is_none();
        for k in inside.into_iter().filter(|k| Some(*k) != base) {
            for p in set(k)?.iter() {
                view.add_pop();
                grown |= e.insert(h, p);
            }
        }
        for p in own {
            view.add_pop();
            grown |= e.insert(h, p);
        }
        match base {
            Some(k) if !grown => Some(k),
            _ => Some(self.intern(e)),
        }
    }

    /// `set`'s index, added when new.
    fn intern(&mut self, set: PSet) -> usize {
        let same = self.by_sig.entry(set.sig()).or_default();
        let found = same
            .iter()
            .copied()
            .find(|k| self.kept.get(*k).is_some_and(|x| x.set.same(&set)));
        found.unwrap_or_else(|| {
            same.push(self.kept.len());
            self.kept.push(Kept { set, walk: None });
            self.kept.len() - 1
        })
    }
}

impl<'a> View<'a> {
    /// The run of the update holding `id`.
    fn pending_run(&self, id: RawId) -> Option<&'a DecodedRun> {
        let (_, r) = self.pending.range(..=(id.agent, id.seq)).next_back()?;
        (r.agent == id.agent && id.seq >= r.start && id.seq < r.end()).then_some(*r)
    }

    /// Whether `t`, readable and outside `in_s`, is in the past of `run`, whose parents are `from`:
    /// the answer of a walk from `from` ([`View::reaches`]), from the walk the runs of one external
    /// set share. `None`: a walked event is not in the view.
    pub(crate) fn reaches_by_set(
        &self,
        run: (u64, u64),
        from: &[RawId],
        t: RawId,
        head: Option<&Head>,
        in_s: &dyn Fn(RawId) -> bool,
    ) -> Option<bool> {
        bench_count!(CausalWalkReachesBySet, 1u64);
        if !self.graph.has(t) {
            return self.walk_once(run, from, t, head, &|x| self.graph.has(x));
        }
        let lt = self.lamport_of(t)?;
        let mut slot = self.by_set.borrow_mut();
        let sets = &mut *slot;
        let k = sets.set(self, run, from)?;
        let kept = sets.kept.get_mut(k)?;
        let o = match &mut kept.walk {
            Some(o) => o,
            none => {
                let roots = kept.set.to_vec();
                roots.iter().for_each(|_| self.add_pop());
                none.insert(Once::of(self, run, &roots, in_s)?)
            }
        };
        self.turns(o, from, (t, lt), lt, head, in_s)
    }
}
