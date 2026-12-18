//! Graph prefix compaction below S: per agent, the changes wholly inside the stability frontier
//! S collapse to
//! a **prefix**: the next seq, the lamport of the prefix's last event, how many changes it
//! held, and its keyed prefix digests. Their entries, their apply-order slots and their
//! agent-line jump marks go.
//!
//! **Why it is sound.** S is causally closed and only advances; every event
//! admitted after compaction has a base containing S, or is refused (a client's: `E182`, the
//! daemon re-bases it; a relay's: `E264 below_stable`, the host resyncs from state). So a
//! compacted event is in the past of every event admitted since, and the queries that would
//! walk into the prefix answer that directly:
//! - `has` and `next_seq`: the prefix holds seqs `0 .. next` (gap-free, as before);
//! - "is `t` in the past" for a compacted `t`: yes;
//!
//! **Digests**. The structure chain links every compacted change's keyed
//! structure digest in seq order; the content chain links their keyed content digests, and is
//! `None` once any of them is erased.
//!
//! **Cost.** Compaction rebuilds the kept part of each agent's line and the apply order, so it
//! runs only when what it drops is at least what it keeps (`Graph::maybe_compact`): amortized
//! O(1) per change over a document's life.

use std::collections::BTreeSet;

use super::digest::prefix_link;
use super::{Graph, RawId};
use crate::cmap::ChunkVec;

/// The prefix of an agent that never compacted.
pub(crate) static EMPTY: Prefix = Prefix {
    next: 0,
    top_lamport: 0,
    changes: 0,
    structure: [0; 32],
    content: None,
    recent: Vec::new(),
    max_at: crate::codec::id::ApplyPos::ZERO,
    c_max: false,
    kind: PrefixKind::Compacted,
};

/// A TIERED agent's floor: an
/// agent whose line is wholly compacted keeps only this, in `Graph::floor`, at a single-replica
/// cut's write (the writer's rule, `Doc::tiers`; under version 3, before 0.0.2, only one whose last
/// event was covered inside C, neither a maximal event of C nor in the frontier); its `AgentLog`
/// and its prefix go. `next` is S's mark on
/// its line and its next seq (`below_s_cut`, `next_seq`, `has`, `compacted`); `top_lamport` is the
/// lamport of `(agent, next − 1)`, so every reader that falls back to the ceiling for an event
/// below the kept lamports keeps a bound ([`Graph::lamport_ceiling`]).
/// Under the single-replica tiered form (graph section version 4, 0.0.2) every wholly compacted
/// agent is tiered, so a floor also keeps M ([`Floor::c_max`]): its top is a maximal event of C, as
/// a prefix's `c_max` says, kept up by each compaction (`Graph::compact`) and carried to the prefix
/// of a returning agent ([`Prefix::of_floor`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Floor {
    /// One past its last seq.
    pub(crate) next: u64,
    /// The lamport of its event `next − 1` ([`Floor::top_lamport`]).
    lamport: u64,
    /// M ([`Floor::c_max`]).
    m: bool,
}

impl Floor {
    /// A floor: one past its last seq, its top's lamport, and M.
    pub(crate) fn new(next: u64, top_lamport: u64, c_max: bool) -> Floor {
        Floor {
            next,
            lamport: top_lamport,
            m: c_max,
        }
    }

    /// The lamport of its event `next − 1`.
    pub(crate) fn top_lamport(&self) -> u64 {
        self.lamport
    }

    /// M: its top is a maximal event of C.
    pub(crate) fn c_max(&self) -> bool {
        self.m
    }

    /// M set.
    fn set_c_max(&mut self, m: bool) {
        self.m = m;
    }
}

impl Prefix {
    /// A returning tiered agent's prefix: its floor, with no kept change of its own (no
    /// `recent` pair, no chains): its events read as compacted below the kept lamports, its top's
    /// lamport kept. A later compaction extends it as any prefix.
    pub(crate) fn of_floor(f: Floor) -> Prefix {
        Prefix {
            next: f.next,
            top_lamport: f.top_lamport(),
            changes: 0,
            structure: [0; 32],
            content: None,
            recent: Vec::new(),
            max_at: crate::codec::id::ApplyPos::ZERO,
            // its floor's M (version 4): a returning agent whose top was a maximal event of C is
            // one still, until a compaction says otherwise (as a prefix's `c_max` before 0.0.2)
            c_max: f.c_max(),
            kind: PrefixKind::Floor,
        }
    }

    /// Whether it is a returning agent's floor, with no compacted change of its own since: its
    /// [`PrefixKind`], set by [`Prefix::of_floor`] alone, never inferred from an empty `recent`
    /// A prefix with no recent pair that is
    /// not a floor (no store or compaction makes one: the codec refuses a prefix without a recent
    /// pair) stays a prefix. Under a test-only bug the floor is inferred from emptiness.
    pub(crate) fn is_floor(&self) -> bool {
        if false {
            return self.next > 0 && self.recent.is_empty();
        }
        let floor = self.kind == PrefixKind::Floor;
        debug_assert!(
            !floor || (self.next > 0 && self.recent.is_empty()),
            "PREFIX-KIND: a floor with a recent pair or no next"
        );
        floor
    }
}

/// What a [`Prefix`] is: SET where it is made, never read
/// off its fields. Its readers (`Prefix::lamport_of`, `Graph::lamport_ceiling`,
/// `Graph::prefix_tops`, `Doc::tiers`) branch on it through [`Prefix::is_floor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefixKind {
    /// Compacted changes of the agent's own ([`EMPTY`] too, before any): what compaction and a
    /// checkpoint's restore make.
    Compacted,
    /// A returning tiered agent's floor ([`Prefix::of_floor`]), until a compaction pushes its first
    /// recent pair.
    Floor,
}

/// A checkpoint's floor as a restore takes it: the tiered agents, ascending (each with its floor,
/// M in it, and F: its top in the frontier), and the changes they hold.
pub(crate) type FloorParts = (Vec<(u64, Floor, bool)>, u64);

/// How many of an agent's last compacted changes keep their start and lamport.
pub(crate) const RECENT: usize = 16;

/// An agent's compacted prefix (`AgentLog::prefix`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Prefix {
    /// Seqs `0 .. next` are compacted (0: nothing is).
    pub(crate) next: u64,
    /// The lamport of event `(agent, next − 1)` (meaningless while `next` is 0).
    pub(crate) top_lamport: u64,
    /// Changes the prefix holds.
    pub(crate) changes: u64,
    /// The keyed structure chain.
    pub(crate) structure: [u8; 32],
    /// The keyed content chain; `None` once a compacted change's content digest was erased.
    pub(crate) content: Option<[u8; 32]>,
    /// Its last [`RECENT`] changes, `(start, lamport)`, ascending (allocated only once an
    /// agent compacts, at the length it holds; its capacity is in the graph's heap).
    pub(crate) recent: Vec<(u64, u64)>,
    /// The highest apply position among its changes (`set_stable_at` below it is a regress:
    /// that position's prefix lacks a compacted change, which is in S).
    pub(crate) max_at: crate::codec::id::ApplyPos,
    /// Whether its last event is a maximal event of the compacted part C (all agents' prefixes):
    /// what S is restored to on a load from a cut.
    pub(crate) c_max: bool,
    /// A floor or compacted changes ([`PrefixKind`]).
    pub(crate) kind: PrefixKind,
}

impl Prefix {
    /// The lamport of compacted seq `seq`, if it is in one of the prefix's last [`RECENT`]
    /// changes (each change's events have its lamport plus their offset).
    pub(crate) fn lamport_of(&self, seq: u64) -> Option<u64> {
        if seq >= self.next {
            return None;
        }
        // a returning tiered agent's floor: its top alone is read (its kind)
        if self.is_floor() {
            return (seq + 1 == self.next).then_some(self.top_lamport);
        }
        let i = self
            .recent
            .partition_point(|(s, _)| *s <= seq)
            .checked_sub(1)?;
        let (s, l) = *self.recent.get(i)?;
        l.checked_add(seq - s)
    }

    /// Its last event, if any.
    pub(crate) fn top(&self, agent: u64) -> Option<RawId> {
        self.next.checked_sub(1).map(|s| RawId::new(agent, s))
    }
}

impl Graph {
    /// The most the lamport of `x` can be, for an event below its agent's kept changes (the graph
    /// no longer holds it): lamports rise at least one per seq on an agent's line, so
    /// it's the oldest kept change's lamport less the seqs between. `None`: nothing is kept.
    /// A tiered agent's is its top's lamport less the seqs between, from its floor.
    pub(crate) fn lamport_ceiling(&self, x: RawId) -> Option<u64> {
        let floor = match self.agents.get(&x.agent) {
            Some(l) => match l.prefix().recent.first() {
                Some(&(s0, l0)) => return Some(l0.saturating_sub(s0.saturating_sub(x.seq))),
                None if l.prefix().is_floor() => {
                    Floor::new(l.prefix().next, l.prefix().top_lamport, false)
                }
                None => return None,
            },
            None => *self.floor.get(&x.agent)?,
        };
        Some(
            floor
                .top_lamport()
                .saturating_sub(floor.next.saturating_sub(1).saturating_sub(x.seq)),
        )
    }

    /// Compact if what would go is at least what stays (amortized O(1) per change). Called
    /// after S advanced.
    pub(crate) fn maybe_compact(&mut self) {
        if self.compaction_fires(self.stable_changes) {
            self.compact();
        }
    }

    /// Whether S holding `stable_changes` whole changes compacts.
    pub(crate) fn compaction_fires(&self, stable_changes: u64) -> bool {
        let ready = stable_changes.saturating_sub(self.compacted);
        let stays = self.changes.saturating_sub(stable_changes);
        self.compaction && ready > 0 && ready >= stays
    }

    /// Collapse every agent's changes wholly inside S into its prefix.
    pub(crate) fn compact(&mut self) {
        // with no cancel nothing is polled: the walk can't refuse
        let r = self.compact_polled(None, &mut 0, crate::history::CancelWalk::CommitStable);
        debug_assert!(r.is_ok(), "an unpolled compaction refused");
    }

    /// [`Graph::compact`] on the Swap's throw-away pre-encode copy (only: `cancel` `Some`): its
    /// cancel polled every [`crate::history::CANCEL_POLL_STRIDE`] changes walked (`walk`, one
    /// count `ticks` with the step's other walks; `MPCE-E1082`). A cancel leaves the graph part
    /// compacted: the caller drops the copy, never keeps it.
    pub(crate) fn compact_polled(
        &mut self,
        cancel: Option<&crate::history::CutCancel>,
        ticks: &mut u64,
        walk: crate::history::CancelWalk,
    ) -> Result<(), crate::refusal::Refusal> {
        let keys: Vec<u64> = self.agents.keys().collect();
        // C's maximal events after this compaction: the old ones and the dropped changes' ends,
        // less every event a dropped change names as a parent or follows on its own line (an
        // old maximal event of C has no descendant in C, so only a dropped change can cover it)
        let mut cand: BTreeSet<RawId> = self
            .agents
            .iter()
            .filter(|(_, l)| l.prefix().c_max)
            .filter_map(|(a, l)| l.prefix().top(*a))
            .collect();
        let mut covered: BTreeSet<RawId> = BTreeSet::new();
        for (a, log) in self.agents.iter() {
            for e in log.entries.iter().take_while(|e| e.end() <= log.stable) {
                crate::history::stride_tick(cancel, ticks, walk)?;
                cand.insert(RawId::new(*a, e.end() - 1));
                covered.extend(e.parents.iter().copied());
                if e.start > 0 {
                    covered.insert(RawId::new(*a, e.start - 1));
                }
            }
        }
        // polled per candidate (one agent's changes may be every candidate: sw)
        let mut c_max: BTreeSet<RawId> = BTreeSet::new();
        for id in cand.difference(&covered) {
            crate::history::stride_tick(cancel, ticks, walk)?;
            c_max.insert(*id);
        }
        let mut dropped = 0u64;
        let mut ckpt_dropped = 0u64;
        // debug builds: every parent a compacted change names, for the closure check at the end
        #[cfg(debug_assertions)]
        let mut named: Vec<RawId> = Vec::new();
        for a in keys.iter().copied() {
            let keyed = self.keyed.clone();
            let Some(log) = self.agents.get_mut(&a) else {
                continue;
            };
            let i = log.entries.partition_point(|e| e.end() <= log.stable);
            if i == 0 {
                continue;
            }
            let mut p = log.prefix().clone();
            // `recent` reserved at the length it will hold: its
            // kept pairs plus this compaction's, at most RECENT; the clone holds exactly its pairs
            let want = p.recent.len().saturating_add(i).min(RECENT);
            p.recent.reserve_exact(want.saturating_sub(p.recent.len()));
            for e in log.entries.iter().take(i) {
                crate::history::stride_tick(cancel, ticks, walk)?;
                #[cfg(debug_assertions)]
                named.extend(e.parents.iter().copied());
                // the change's structure digest is not kept: computed here, once, as it joins the
                // prefix's chain (a function of the entry's own fields)
                p.structure = prefix_link(
                    &keyed,
                    false,
                    a,
                    &p.structure,
                    &e.structure_digest_keyed(&keyed, a),
                );
                // `Graph::set_stable` refused anything owed here before S moved
                p.content = match (p.content, e.content.known()) {
                    // a fresh prefix starts its content chain from zero
                    (c, Some(d)) if c.is_some() || p.changes == 0 => {
                        Some(prefix_link(&keyed, true, a, &c.unwrap_or([0; 32]), &d))
                    }
                    _ => None,
                };
                p.top_lamport = e.lamport_at(e.end() - 1);
                if p.recent.len() == RECENT {
                    p.recent.remove(0);
                }
                p.recent.push((e.start, e.lamport));
                // a floor's first recent pair makes it a compacted prefix
                p.kind = PrefixKind::Compacted;
                p.max_at = p.max_at.max(e.at);
                p.next = e.end();
                p.changes += 1;
            }
            let mut entries = ChunkVec::default();
            for e in log.entries.iter_from(i) {
                crate::history::stride_tick(cancel, ticks, walk)?;
                entries.push(e.clone());
            }
            // the gauge's listed changes: the dropped ones leave it
            let mut gone = 0u64;
            for e in log.entries.iter().take(i) {
                crate::history::stride_tick(cancel, ticks, walk)?;
                gone += super::metering::ckpt_entry_bytes(a, e);
            }
            ckpt_dropped = ckpt_dropped.saturating_add(gone);
            let mut ext = ChunkVec::default();
            for s in log.ext.iter().filter(|s| **s >= p.next) {
                ext.push(*s);
            }
            log.entries = entries;
            log.ext = ext;
            // the marks of the dropped changes go with them
            log.prune_ext_child(p.next);
            log.pfx = Some(Box::new(p));
            dropped += i as u64;
        }
        if dropped == 0 {
            return Ok(());
        }
        // every prefix's top: maximal in C or not (an agent that didn't compact now may have
        // lost its maximality to another's dropped change)
        for a in keys {
            if let Some(p) = self.agents.get_mut(&a).and_then(|l| l.pfx.as_mut()) {
                p.c_max = p
                    .next
                    .checked_sub(1)
                    .is_some_and(|s| c_max.contains(&RawId::new(a, s)));
            }
        }
        // and every tiered agent's M: a dropped change that covers its top ends it (a tiered agent
        // has no change of its own to drop); O(the covered events), never the whole floor
        bench_count!(CompactFloorM, covered.len());
        for e in &covered {
            crate::history::stride_tick(cancel, ticks, walk)?;
            if let Some(f) = self.floor.get_mut(&e.agent) {
                if f.c_max() && f.next.checked_sub(1) == Some(e.seq) {
                    f.set_c_max(false);
                }
            }
        }
        self.compacted = self.compacted.saturating_add(dropped);
        self.ckpt_change_bytes = self.ckpt_change_bytes.saturating_sub(ckpt_dropped);
        // each dropped change's structure digest, computed here (not kept with it): charged to the
        // document's work (compaction is host-driven, by an S advance: no sender, no debit), at a
        // new change's per-change constant, at least the eager path's digest share
        self.deferred_digests = self.deferred_digests.saturating_add(dropped);
        let m = self.charge_m();
        self.work_total = self
            .work_total
            .saturating_add(super::work::units(0, 0, m).saturating_mul(dropped));
        let mut order = ChunkVec::default();
        for &(a, s) in self.order.iter() {
            crate::history::stride_tick(cancel, ticks, walk)?;
            if !self.agents.get(&a).is_some_and(|l| l.compacted(s)) {
                order.push((a, s));
            }
        }
        self.order = order;
        self.prefix = (0, self.prefix_tops());
        self.compacted_max_at = self
            .agents
            .iter()
            .map(|(_, l)| l.prefix().max_at.get())
            .max()
            .unwrap_or(0);
        swph_acc!("cs.trim_cut_index", self.trim_cut_index());
        self.heap = swph_acc!("cs.recount_heap", self.recount_heap());
        #[cfg(debug_assertions)]
        if let Err(e) = self.compacted_closed(&named) {
            panic!("compaction left C open: {e}");
        }
        Ok(())
    }

    /// Right after a compaction: every agent's compacted prefix ends
    /// exactly at its S mark (`AgentLog::stable`), and every parent in `named` (those of the
    /// changes just compacted) is compacted: C is down-closed. `Err`: a fixed `COMPACT-CLOSED-`
    /// tag and the agent, seqs and marks (no content). Debug builds after every compaction
    /// (`compact`), and the property tests' check (`engine_compact_closed.rs`).
    #[cfg(debug_assertions)]
    pub(crate) fn compacted_closed(&self, named: &[RawId]) -> Result<(), String> {
        for (a, l) in self.agents.iter() {
            let next = l.prefix().next;
            if next != l.stable {
                return Err(format!(
                    "COMPACT-CLOSED-mark agent={a} prefix_next={next} s_mark={}",
                    l.stable
                ));
            }
        }
        for p in named {
            if !self.compacted(*p) {
                return Err(format!(
                    "COMPACT-CLOSED-parent agent={} seq={}",
                    p.agent, p.seq
                ));
            }
        }
        Ok(())
    }

    /// The d cut's index without the positions before the latest compacted one (the cut takes
    /// no base there): a compacted graph keeps its index for the changes it keeps.
    fn trim_cut_index(&mut self) {
        let keep = self.compacted_max_at;
        if keep <= self.pos_from.saturating_add(1) {
            return;
        }
        let skip = usize::try_from(keep - self.pos_from - 1).unwrap_or(usize::MAX);
        let mut index = ChunkVec::default();
        for x in self.pos_index.iter_from(skip.min(self.pos_index.len())) {
            index.push(*x);
        }
        self.pos_index = index;
        self.pos_from = keep - 1;
    }

    /// The tops of every compacted prefix: where the apply-order cursor starts (its versions
    /// then contain the compacted part, which S does).
    ///
    /// Cost: O(agent lines + floor) per call, by design under graph section version 4:
    /// it scans every agent line and every floor entry, at most the floor's size
    /// plus the prefixes, once per compaction (every compaction rebuilds the cursor). Before
    /// version 4 it scanned the agent lines alone.
    pub(crate) fn prefix_tops(&self) -> BTreeSet<RawId> {
        bench_count!(PrefixTopsScan, self.agents.len() + self.floor.len());
        // a returning agent's floor, and a tiered agent, only when its top is a maximal event of C
        // (M, version 4): a tier before 0.0.2 never took one
        let mut tops: BTreeSet<RawId> = self
            .agents
            .iter()
            .filter(|(_, l)| !l.prefix().is_floor() || l.prefix().c_max)
            .filter_map(|(a, l)| l.prefix().top(*a))
            .collect();
        tops.extend(
            self.floor
                .iter()
                .filter(|(_, f)| f.c_max())
                .filter_map(|(a, f)| f.next.checked_sub(1).map(|s| RawId::new(*a, s))),
        );
        tops
    }

    /// The graph's heap counted afresh from its structures, exactly as `push_entry` counts it
    /// incrementally (`metering.rs`).
    pub(crate) fn recount_heap(&self) -> u64 {
        let mut h = (self.agents.heap_bytes()
            + self.order.heap_bytes()
            + self.pos_index.heap_bytes()
            + self.floor.heap_bytes()) as u64;
        for (_, l) in self.agents.iter() {
            h += (l.entries.heap_bytes() + l.ext.heap_bytes() + l.ext_child_bytes()) as u64;
            if let Some(p) = &l.pfx {
                h += (std::mem::size_of::<Prefix>()
                    + p.recent.capacity() * std::mem::size_of::<(u64, u64)>())
                    as u64;
            }
            h += l
                .entries
                .iter()
                .map(|e| super::metering::parents_bytes(&e.parents))
                .sum::<u64>();
        }
        h
    }

    /// A purge reached a compacted change of `agent`: its content chain goes (no stored digest
    /// may cover erased content). `false` if `agent` has no
    /// compacted prefix.
    pub(crate) fn erase_prefix_content(&mut self, agent: u64) -> bool {
        match self.agents.get_mut(&agent) {
            Some(l) => match l.pfx.as_mut() {
                Some(p) => {
                    p.content = None;
                    true
                }
                None => false,
            },
            _ => false,
        }
    }

    /// Whether the closure of `of` (held events) contains every compacted event, as the read
    /// paths need before they answer for a compacted event. `true` when nothing is
    /// compacted; otherwise the floored walk (O(changes above S)) says whether `of` contains
    /// S, which contains the compacted part: so a version lacking only some of S's
    /// uncompacted part also answers `false` (conservative: the caller refuses with `E262`).
    pub(crate) fn covers_compacted(&self, of: &[RawId]) -> Option<bool> {
        if !self.is_compacted() {
            return Some(true);
        }
        match super::causal::View::of(self).only_in_above(&self.frontier(), of)? {
            super::causal::Walk::Done { .. } => Some(true),
            _ => Some(false),
        }
    }

    /// The graph a compacted checkpoint describes: its
    /// prefixes, then its changes above them ([`Graph::restore_into`]). **S is restored to
    /// exactly the compacted part C**: its maximal events are the
    /// prefix tops marked so, each prefix agent's mark is its `next`; with no prefix S stays
    /// unset. **Then S is raised to `stable`, which every caller decides** (nothing restores
    /// without deciding S): the S the caller holds for this graph,
    /// a store's from its S record (0x07), a test's from the graph it reloads; empty: C alone.
    /// `stable` must cover C (`Graph::set_stable`'s rules). `prefixes`: per agent (strictly
    /// ascending), its prefix and whether its top is in the frontier. `None` if anything is off
    /// (`MPCE-E563`).
    pub(crate) fn restore_compacted(
        key: super::DigestKey,
        prefixes: Vec<(u64, Prefix, bool)>,
        entries: Vec<(u64, super::Entry)>,
        stable: &[RawId],
    ) -> Option<Graph> {
        Self::restore_compacted_why(key, prefixes, entries, stable).ok()
    }

    /// [`Graph::restore_compacted`], saying why it refused (`super::store::RestoreRefused`).
    pub(crate) fn restore_compacted_why(
        key: super::DigestKey,
        prefixes: Vec<(u64, Prefix, bool)>,
        entries: Vec<(u64, super::Entry)>,
        stable: &[RawId],
    ) -> Result<Graph, super::store::RestoreRefused> {
        Self::restore_floored_why(key, prefixes, (Vec::new(), 0), entries, stable)
    }

    /// [`Graph::restore_compacted_why`] with a floor (the checkpoint's graph section version
    /// 2): `floor` is the tiered agents (strictly ascending, none with a prefix) and the changes they
    /// hold. Each restores to its floor alone: its seqs are compacted, S's mark on its line is its
    /// next, and its top's lamport bounds its events' (`Graph::lamport_ceiling`).
    pub(crate) fn restore_floored_why(
        key: super::DigestKey,
        prefixes: Vec<(u64, Prefix, bool)>,
        floor: FloorParts,
        entries: Vec<(u64, super::Entry)>,
        stable: &[RawId],
    ) -> Result<Graph, super::store::RestoreRefused> {
        let mut hit = false;
        Self::restore_compacted_checked(key, prefixes, floor, entries, stable, &mut hit)
            .ok_or(super::store::RestoreRefused::of(hit))
    }

    fn restore_compacted_checked(
        key: super::DigestKey,
        prefixes: Vec<(u64, Prefix, bool)>,
        floor: FloorParts,
        entries: Vec<(u64, super::Entry)>,
        stable: &[RawId],
        ceiling: &mut bool,
    ) -> Option<Graph> {
        let mut g = Graph::new(key);
        // the floor first (its agents hold no prefix: the codec refuses one in both)
        let (tiered, floor_changes) = floor;
        let mut in_frontier: Vec<RawId> = Vec::new();
        let mut c_tops: Vec<RawId> = Vec::new();
        let mut last = 0u64;
        for (a, f, top_in_frontier) in tiered {
            if !super::valid_agent(a)
                || a <= last
                || f.next == 0
                || f.next - 1 > super::COUNTER_MAX
                || f.top_lamport() < f.next - 1
                || f.top_lamport() > super::COUNTER_MAX
            {
                return None;
            }
            last = a;
            // version 4's flags, as a prefix's (below): M puts the top in S and the frontier, F in
            // the frontier
            let top = RawId::new(a, f.next - 1);
            // F => M: a top in the frontier is one of C's maximal events (no change covers it), so
            // a checkpoint naming one in the frontier but not maximal contradicts itself (the
            // writer never writes it): the load check, `MPCE-E563` at record 1, nothing opened
            if top_in_frontier && !f.c_max() {
                return None;
            }
            if f.c_max() {
                g.stable.insert(top);
                g.frontier.insert(top);
                c_tops.push(top);
            }
            if top_in_frontier {
                g.frontier.insert(top);
                in_frontier.push(top);
            }
            g.events = g.events.checked_add(f.next)?;
            g.max_agent = g.max_agent.max(a);
            g.floor.insert(a, f);
        }
        g.changes = g.changes.checked_add(floor_changes)?;
        g.compacted = g.compacted.checked_add(floor_changes)?;
        g.floor_changes = floor_changes;
        // whether the checkpoint holds a prefix (each one is restored below, or the restore
        // refuses): the empty-frontier check after the restore reads it
        let any_prefix = !prefixes.is_empty();
        let mut last = 0u64;
        for (a, mut p, top_in_frontier) in prefixes {
            let (start, lamport) = *p.recent.last()?;
            debug_assert!(
                p.changes >= 1
                    && !p.recent.is_empty()
                    && p.recent.len() as u64 <= p.changes
                    && p.changes <= p.next,
                "a prefix change count past the codec's bounds reached restore_compacted"
            );
            if !super::valid_agent(a)
                || a <= last
                || g.floor.contains_key(&a)
                || p.next == 0
                || !p
                    .recent
                    .windows(2)
                    .all(|w| matches!(w, [x, y] if x.0 < y.0))
                || start >= p.next
                || p.next - 1 > super::COUNTER_MAX
            {
                return None;
            }
            last = a;
            p.top_lamport = lamport
                .checked_add(p.next - 1 - start)
                .filter(|l| *l <= super::COUNTER_MAX)?;
            let top = RawId::new(a, p.next - 1);
            // F => M, as a floor's (above): a prefix top in the frontier not marked C-maximal is
            // the load check, `MPCE-E563` at record 1, nothing opened
            if top_in_frontier && !p.c_max {
                return None;
            }
            if p.c_max {
                g.stable.insert(top);
                g.frontier.insert(top);
                c_tops.push(top);
            }
            if top_in_frontier {
                g.frontier.insert(top);
                in_frontier.push(top);
            }
            g.events = g.events.checked_add(p.next)?;
            g.changes = g.changes.checked_add(p.changes)?;
            g.compacted = g.compacted.checked_add(p.changes)?;
            // the gauge's ID width: an agent held only as a prefix counts too (as it did live)
            g.max_agent = g.max_agent.max(a);
            // the gauge: the prefix as it is restored, at its most
            g.ckpt_prefix_pairs = g
                .ckpt_prefix_pairs
                .saturating_add(super::metering::prefix_pairs(p.changes));
            let log = g.agents.entry_or_default(a);
            log.stable = p.next;
            log.pfx = Some(Box::new(p));
        }
        g.stable_changes = g.compacted;
        g.prefix = (0, g.prefix_tops());
        let cmax = g
            .agents
            .iter()
            .map(|(_, l)| l.prefix().max_at.get())
            .max()
            .unwrap_or(0);
        let mut g = g.restore_checked(entries, (cmax > 0).then_some(cmax), ceiling)?;
        // a prefix top named in the frontier is a maximal event: no listed change covers it; and a
        // maximal event of C that isn't named in the frontier is one a listed change covers (else
        // the checkpoint contradicts itself, and the index it gives would be wrong: the load check,
        // `MPCE-E563` at record 1)
        if !in_frontier.iter().all(|t| g.frontier.contains(t))
            || c_tops
                .iter()
                .any(|t| g.frontier.contains(t) && !in_frontier.contains(t))
        {
            return None;
        }
        // every compacted change is covered by an event at the head: a listed change, a prefix top
        // in the frontier or a floor top at the head. A checkpoint that holds any compacted agent
        // (a floor agent or a prefix) under an empty frontier has none, so its changes would sit
        // under no head at all, and the document would open with a head other than the one the
        // checkpoint was written with. No writer writes it, at any graph section version: a
        // document that holds a change has a head, and its checkpoint names it (version 4's as its
        // floor tops at the head; a version 2 or 3 tiered top is never one of C's maximal events,
        // so there a prefix top or a listed change is). The load check, `MPCE-E563` at record 1,
        // nothing opened, at every version
        if (g.floor.len() > 0 || any_prefix) && g.frontier.is_empty() {
            return None;
        }
        g.compacted_max_at = cmax;
        g.heap = g.recount_heap();
        // the caller's S, over C (compaction is off on a new graph, so this moves S only)
        if !stable.is_empty() {
            g.set_stable(stable).ok()?;
        }
        Some(g)
    }

    /// Changes compacted away (all agents).
    pub(crate) fn compacted_changes(&self) -> u64 {
        self.compacted
    }

    /// Whether any change is compacted.
    pub(crate) fn is_compacted(&self) -> bool {
        self.compacted > 0
    }

    /// S per agent, ascending: `(agent, mark)` for every agent with events in S (seqs `0 .. mark`
    /// are in S), O(agents). What `Doc::set_stable` and a load's replay diff around an advance for
    /// the text layer's `on_stable_advanced` hook.
    pub(crate) fn stable_marks(&self) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = self
            .agents
            .iter()
            .map(|(a, l)| (*a, l.stable))
            .filter(|x| x.1 > 0)
            .collect();
        // the tiered agents: wholly in S
        out.extend(self.floor.iter().map(|(a, f)| (*a, f.next)));
        out.sort_unstable();
        out
    }

    /// The compacted part C per agent, ascending: `(agent, next)` for every agent with a
    /// prefix (seqs `0 .. next` are in C). What the text layer collapses below.
    pub(crate) fn prefix_nexts(&self) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = self
            .agents
            .iter()
            .map(|(a, l)| (*a, l.prefix().next))
            .filter(|x| x.1 > 0)
            .collect();
        // the tiered agents: wholly in C
        out.extend(self.floor.iter().map(|(a, f)| (*a, f.next)));
        out.sort_unstable();
        out
    }
}
